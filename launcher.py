import fcntl
import json
import os
import pathlib
import re
import signal
import socket
import subprocess as sp
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
E = os.environ


def load_config():
    p = pathlib.Path(E.get('CONFIG', str(ROOT / '.8b.env')))
    if p.exists():
        for line in p.read_text().splitlines():
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            k, sep, v = line.partition('=')
            if not sep or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', k.strip()):
                raise ValueError(f'Invalid config line in {p}')
            E.setdefault(k.strip(), v.split('#',1)[0].strip().strip('"\''))


load_config()
LOGS = pathlib.Path(E.get('LOGS', '/kaggle/working/logs' if pathlib.Path('/kaggle/working').exists() else str(ROOT/'logs'))).resolve()
LOGS.mkdir(parents=True, exist_ok=True)
PIDFILE = LOGS/'supervisor.json'


def identity(pid):
    try:
        fields = pathlib.Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except (OSError, IndexError):
        return None


def running():
    try:
        info = json.loads(PIDFILE.read_text())
        pid = int(info['pid'])
        if pid > 1 and identity(pid) == info['start'] and str(ROOT/'launcher.py') in pathlib.Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0'):
            return pid
    except (OSError, ValueError, KeyError):
        pass
    return None


def integer(k, d, lo=1, hi=2**31-1):
    n = int(E.get(k,str(d)))
    if not lo <= n <= hi:
        raise ValueError(f'{k} out of range')
    return n


def fraction(k,d):
    n = float(E.get(k,str(d)))
    if not 0 < n < 1:
        raise ValueError(f'{k} must be between 0 and 1')
    return str(n)


def config():
    if E.get('MODEL_SIZE','8b') != '8b':
        raise ValueError('30B replica layout unsupported on 2xT4; see ARCHITECTURE.md')
    if E.get('MODEL_NAME','qwen3-8b') != 'qwen3-8b':
        raise ValueError('Contest served model name must be qwen3-8b')
    ports = [integer(k,d,1024,65535) for k,d in [('PORT',8000),('GPU0_PORT',8001),('GPU1_PORT',8002)]]
    if len(set(ports)) != 3:
        raise ValueError('Ports must be distinct')
    gpus = [E.get('GPU0_ID','0'), E.get('GPU1_ID','1')]
    if len(set(gpus)) != 2 or not all(re.fullmatch(r'\d+|GPU-[0-9a-fA-F-]+',g) for g in gpus):
        raise ValueError('Distinct GPU IDs required')
    mode = E.get('SPEC_METHOD','draft_model')
    if mode not in ('draft_model','ngram','none'):
        raise ValueError('SPEC_METHOD must be draft_model, ngram or none')
    local = pathlib.Path(E.get('MODEL_LOCAL','/kaggle/input/qwen3-8b-awq'))
    model = E.get('MODEL',str(local) if (local/'config.json').is_file() else 'Qwen/Qwen3-8B-AWQ')
    max_len = integer('MAX_LEN',8192)
    common = ['vllm','serve',model,'--served-model-name','qwen3-8b','--dtype','half','--quantization','awq','--max-model-len',str(max_len),'--max-num-batched-tokens',str(integer('MAX_BATCHED',4096)),'--enable-prefix-caching','--host','127.0.0.1','--generation-config',E.get('GENERATION_CONFIG','auto')]
    for key, flag in [('MODEL_REVISION','--revision'),('TOKENIZER_REVISION','--tokenizer-revision')]:
        if E.get(key): common += [flag,E[key]]
    args = []
    for i in range(2):
        seqs = integer('MAX_NUM_SEQS' if i == 0 else 'SPEC_MAX_NUM_SEQS', 48 if i == 0 else 32)
        cmd = common + ['--max-num-seqs',str(seqs),'--gpu-memory-utilization',fraction('GPU_UTIL' if i==0 else 'SPEC_GPU_UTIL',.90 if i==0 else .90),'--port',str(ports[i+1])]
        if i==1 and mode!='none':
            spec = {'num_speculative_tokens':integer('SPEC_TOKENS',3,1,16)}
            if mode=='ngram': spec.update(method='ngram',prompt_lookup_min=2,prompt_lookup_max=4)
            else:
                spec.update(model=E.get('SPEC_MODEL','Qwen/Qwen3-0.6B'))
                if E.get('SPEC_REVISION'): spec['revision']=E['SPEC_REVISION']
            cmd += ['--speculative-config',json.dumps(spec)]
        args.append(cmd)
    env = dict(E, BACKENDS=','.join(f'http://127.0.0.1:{p}' for p in ports[1:]),PORT=str(ports[0]),HOST='127.0.0.1',SPEC_BACKENDS='1' if mode!='none' else '',MODEL_NAME='qwen3-8b',MAX_OUTPUT_TOKENS=str(max_len))
    env.setdefault('BACKEND_CAPS','64,64')
    env.setdefault('MAX_INFLIGHT','128')
    env.setdefault('OMP_NUM_THREADS','1')
    return ports,gpus,args,env


def prepare(ports,gpus,args,env):
    for p in ports:
        with socket.socket() as s:
            s.bind(('127.0.0.1',p))
    sp.run(['nvidia-smi','-L'],check=True)
    version = E.get('VLLM_VERSION','0.11.2')
    if not re.fullmatch(r'\d+\.\d+\.\d+(?:[a-zA-Z0-9.+-]*)?',version):
        raise ValueError('VLLM_VERSION must be exact')
    check = f'import vllm; assert vllm.__version__.split("+")[0] == {version!r}'
    if sp.run([sys.executable,'-c',check],capture_output=True).returncode:
        cmd = [sys.executable,'-m','pip','install',f'vllm=={version}']
        wheels = pathlib.Path(E.get('WHEELS','/kaggle/input/vllm-wheels'))
        if wheels.is_dir(): cmd += ['--no-index','--find-links',str(wheels)]
        sp.run(cmd,check=True)
        sp.run([sys.executable,'-c',check],check=True)
    sp.run([sys.executable,'-c','import fastapi,httpx,uvicorn'],check=True)
    for gpu in gpus:
        sp.run([sys.executable,'-c','import torch; assert torch.cuda.device_count()==1; print(torch.cuda.get_device_properties(0)); assert torch.cuda.get_device_capability(0)>=(7,5)'],env=dict(env,CUDA_VISIBLE_DEVICES=gpu),check=True)
    helptext = sp.check_output(['vllm','serve','--help'],text=True,stderr=sp.STDOUT)
    if E.get('ATTN','TRITON_ATTN'):
        if '--attention-backend' in helptext:
            for cmd in args: cmd += ['--attention-backend',E.get('ATTN','TRITON_ATTN')]
        else: env['VLLM_ATTENTION_BACKEND']=E.get('ATTN','TRITON_ATTN')
    (LOGS/'commands.json').write_text(json.dumps(args,indent=2))
    sp.run(['nvidia-smi'],check=True)
    with (LOGS/'pip-freeze.txt').open('w') as f: sp.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)


def supervise():
    lock = (LOGS/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    PIDFILE.write_text(json.dumps({'pid':os.getpid(),'start':identity(os.getpid())}))
    children = []
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    try:
        ports,gpus,args,env=config()
        prepare(ports,gpus,args,env)
        def launch(cmd, childenv, name):
            with (LOGS/f'{name}.log').open('w') as f:
                p=sp.Popen(cmd,env=childenv,stdout=f,stderr=sp.STDOUT,start_new_session=True)
            children.append(p)
        for i in range(2): launch(args[i],dict(env,CUDA_VISIBLE_DEVICES=gpus[i]),f'vllm_gpu{i}')
        launch([sys.executable,str(ROOT/'router.py')],env,'router')
        while not stopping:
            if children[2].poll() is not None or all(p.poll() is not None for p in children[:2]):
                raise RuntimeError('router or both backends exited')
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        signal.signal(signal.SIGINT,signal.SIG_IGN)
        if len(children)==3 and children[2].poll() is None:
            children[2].terminate()
            try: children[2].wait(timeout=35)
            except sp.TimeoutExpired: pass
        for p in children:
            try: os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError: pass
        end=time.monotonic()+10
        for p in children:
            try: p.wait(timeout=max(0,end-time.monotonic()))
            except sp.TimeoutExpired: pass
        for p in children:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
        for p in children: p.wait()
        PIDFILE.unlink(missing_ok=True)


def start():
    ports,*_=config()
    if running(): raise RuntimeError('Already running; use stop first')
    wait=integer('WAIT_SECONDS',900)
    begin=time.monotonic()
    with (LOGS/'supervisor.log').open('w') as f:
        proc=sp.Popen([sys.executable,str(ROOT/'launcher.py'),'_supervise'],stdout=f,stderr=sp.STDOUT,start_new_session=True)
    try:
        while time.monotonic()-begin<wait:
            if proc.poll() is not None: raise RuntimeError('Supervisor exited')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{ports[0]}/ready',timeout=1) as response:
                    if response.status==200 and running()==proc.pid:
                        print(f'READY {time.monotonic()-begin:.1f}s http://127.0.0.1:{ports[0]}'); return
            except OSError: pass
            time.sleep(1)
        raise TimeoutError('Startup deadline exceeded')
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=50)
            except sp.TimeoutExpired: proc.kill(); proc.wait()
        print(f'Startup failed: inspect {LOGS}',file=sys.stderr)
        raise


if __name__=='__main__':
    command=sys.argv[1] if len(sys.argv)>1 else 'start'
    if command=='_supervise': supervise()
    elif command=='start': start()
    elif command=='stop':
        pid=running()
        if pid:
            os.kill(pid,signal.SIGTERM)
            for _ in range(60):
                if not running(): break
                time.sleep(1)
            else: raise RuntimeError('Supervisor did not stop; inspect logs')
    elif command=='status': print(running() or 'stopped')
    elif command=='plan': print(json.dumps(config()[2],indent=2))
    else: raise SystemExit('Usage: run.sh [start|stop|status|plan]')