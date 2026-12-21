"""Optional one-time installation for the Apple silicon edition. Does not enable features."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request

REPOS={
    'z-image-turbo':'Tongyi-MAI/Z-Image-Turbo/resolve/f332072aa78be7aecdf3ee76d5c247082da564a6',
    'vision':'ggml-org/Qwen3-VL-2B-Instruct-GGUF/resolve/ea6a11058182570be6436b9a2e4ee7f7b49f908d',
    'flux':'mlx-community/FLUX.2-klein-4B-4bit/resolve/1cebb9b45c21ece14a42615b16bf5fa4de9b56da'
}
FILES={
    "vision/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf": "69066c8f279ec85ff48ab4059f6ebba0d2932ca57667f2bbdac7d9805bca9e7b",
    "vision/Qwen3-VL-2B-Instruct-Q8_0.gguf": "b7802e29f71a9e5b5e3f83f613df898a2204342dcea71a231ea501d481813c39",
    "flux/tokenizer/tokenizer_config.json": "779410a34a98fb2c6c925a1be6f24d632f1723473161b037f6676eb6c04886c6",
    "flux/tokenizer/tokenizer.json": "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
    "flux/tokenizer/chat_template.jinja": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
    "flux/transformer/1.safetensors": "cc06d157e656857a47d429b1869314ccb136b986d43d92792674c3319f6ea560",
    "flux/transformer/0.safetensors": "0834a7f4c1c933b1abbdbad67ece489b60f308d478ffd2c14c73950bb2a43a54",
    "flux/transformer/model.safetensors.index.json": "9385ea2b8d473fdbb6fdff8d1e6678466d65815ed517c00da396a81e45997cc7",
    "flux/text_encoder/1.safetensors": "b4290e224bfc0aedce3ff3f500e1dcbf9b7ec6232e755daa1b469d92accaf1f2",
    "flux/text_encoder/0.safetensors": "4e6e8808772e8d2451fb956521d11150521e2dbe26387512c906ec7cca5543af",
    "flux/text_encoder/model.safetensors.index.json": "373e85c5349d9575dd52d84e881c8031b07880ac8a34ba20ecddc78ac87248b7",
    "flux/vae/0.safetensors": "8e83c0cd6c9f697a5966f198ab59470f9db51906ae82adae314f3580792d1cb1",
    "flux/vae/model.safetensors.index.json": "f1b4b3083865554d05cea71b422037db40ed646fd724060fcee6d94362c56e37",
    "u2netp.onnx": "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
}


Z_FILES={
    "z-image-turbo/model_index.json": "18a90e1bc117a29a8b7961bb200c86ff0b9704609e87c7171511dc724fcdc9d3",
    "z-image-turbo/scheduler/scheduler_config.json": "3b979ab0956e4f5e8d02ec409ac6a4ece1555191d15bd10788fdc85fea5d13fc",
    "z-image-turbo/text_encoder/config.json": "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
    "z-image-turbo/text_encoder/generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "z-image-turbo/text_encoder/model-00001-of-00003.safetensors": "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
    "z-image-turbo/text_encoder/model-00002-of-00003.safetensors": "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
    "z-image-turbo/text_encoder/model-00003-of-00003.safetensors": "7ca841ee75b9c61267c0c6148fd8d096d3d21b6d3e161256a9b878154f91fc52",
    "z-image-turbo/text_encoder/model.safetensors.index.json": "6dc0981b8829fead746441f68f38f24c5ca4a3a66351f652c26c6df0efc43ab2",
    "z-image-turbo/tokenizer/merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "z-image-turbo/tokenizer/tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "z-image-turbo/tokenizer/tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "z-image-turbo/tokenizer/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "z-image-turbo/transformer/config.json": "06d49d1ae533f825c4704cc616fc8bc7826e9d449dde292cc7a95163c69af24a",
    "z-image-turbo/transformer/diffusion_pytorch_model-00001-of-00003.safetensors": "95facd593e2549e8252acb571c653d57f7ddb7f1060d4e81712f152555a88804",
    "z-image-turbo/transformer/diffusion_pytorch_model-00002-of-00003.safetensors": "a4bbe43ee184a1fb5af4b412d27555f532893bdc3165b1149e304ed82b5d7015",
    "z-image-turbo/transformer/diffusion_pytorch_model-00003-of-00003.safetensors": "aba4e37a590e63210878160a718d916d80398f4e1f78ab6c9b2b2a00d92769fa",
    "z-image-turbo/transformer/diffusion_pytorch_model.safetensors.index.json": "182a119d8018bfc61c9a62685a384af3b7d4a2f8aabbe766e07c9e1eda5b97ab",
    "z-image-turbo/vae/config.json": "e80af1e64a71883a9d10c3159d2e493e5934508da57852f6a180ae6ae63b14bd",
    "z-image-turbo/vae/diffusion_pytorch_model.safetensors": "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3"
}


def prepare_zimage(folder,env):
    """Convert the verified upstream checkpoint offline, then publish atomically."""
    source=folder/'z-image-turbo'
    target=folder/'z-image-turbo-mlx-q8'
    if target.exists():
        if target.is_symlink():raise ValueError('Choose a local Z-Image installation folder.')
        record=json.loads((target/'installed.json').read_text())
        if record.get('source')==REPOS['z-image-turbo'] and record.get('files') and all(
                (target/key).is_file() and (target/key).stat().st_size==size for key,size in record['files'].items()):
            return
        raise ValueError('Incomplete Z-Image installation. Move the existing MLX folder before reinstalling.')
    print('Preparing Z-Image Turbo for Apple silicon in',folder,flush=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-z-',dir=folder) as tmp:
        work=Path(tmp)
        stage=work/'z-image-turbo-mlx-q8'
        settings=dict(os.environ,HOME=tmp,TMPDIR=tmp,XDG_CACHE_HOME=str(work/'cache'),
                      MFLUX_MODELS_DIR=str(folder),HF_HOME=str(work/'hf'),HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1',MPLCONFIGDIR=str(work/'mpl'),HF_HUB_DISABLE_TELEMETRY='1')
        subprocess.run([env/'bin/python','-I',env/'bin/mflux-save','--model',source,
                        '--base-model','z-image-turbo','--quantize','8','--path',stage],
                       env=settings,cwd=tmp,check=True)
        files={str(f.relative_to(stage)):f.stat().st_size for f in stage.rglob('*') if f.is_file()}
        if 'tokenizer/tokenizer.json' not in files or not all(
            any(k.startswith(name+'/') and k.endswith('.safetensors') for k in files)
            for name in ('transformer','text_encoder','vae')):
            raise ValueError('Missing a required Z-Image component after conversion.')
        (stage/'installed.json').write_text(json.dumps(dict(model='Tongyi-MAI/Z-Image-Turbo',
            source=REPOS['z-image-turbo'],files=files),indent=2))
        stage.rename(target)


def install():
    if platform.system()!='Darwin' or platform.machine()!='arm64' or sys.version_info[:2]!=(3,13):
        raise SystemExit('This optional package needs Apple silicon and Python 3.13.')
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--z-image',action='store_true',help='Install only the optional Z-Image Turbo generator (33 GB download plus 11 GB local MLX copy).')
    options=parser.parse_args()
    support=Path.home()/'Library/Application Support/LLMario2'
    prefs=support/'storage.json'
    base=Path.home()/'LLMario Models'
    if prefs.exists():
        cfg=json.loads(prefs.read_text())
        volume=Path(cfg['volume'])
        base=Path(cfg['folder'])
        if not volume.is_mount() or not (base/'Studio').resolve().is_relative_to(volume.resolve()):
            raise SystemExit('Connect the configured model volume first.')
    folder=base/'Studio'
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    env=support/'media-env'
    if not (env/'bin/python').exists():
        subprocess.run([sys.executable,'-m','venv',str(env)],check=True)
    if not (env/'bin/pip').exists():
        subprocess.run([str(env/'bin/python'),'-m','ensurepip','--default-pip'],check=True)
    subprocess.run([str(env/'bin/python'),'-m','pip','install','mflux==0.25.0','onnxruntime==1.32.0'],check=True)
    def get(item):
        name,digest=item
        path=folder/name
        if not path.resolve().is_relative_to(folder.resolve()):raise ValueError('Invalid model folder.')
        if path.is_file():
            with path.open('rb') as src:
                if hashlib.file_digest(src,'sha256').hexdigest()==digest:return
            raise ValueError(f'Conflicting file, move it before installing: {path}')
        if name=='u2netp.onnx':
            url='https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx'
        else:
            key,filename=name.split('/',1)
            url='https://huggingface.co/'+REPOS[key]+'/'+filename
        print('Downloading',name,flush=True)
        path.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            tmp=Path(f.name)
            try:
                with urllib.request.urlopen(url,timeout=120) as response:shutil.copyfileobj(response,f,1024**2)
                f.seek(0)
                if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('Incomplete download: '+name)
                os.replace(tmp,path)
            finally:tmp.unlink(missing_ok=True)
    selected=Z_FILES if options.z_image else FILES
    with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(get,selected.items()))
    if options.z_image:prepare_zimage(folder,env)
    print('Models verified in',folder)
    print('Open Settings in LLMario and turn on Image tools when you want to use them.')


if __name__=='__main__':install()
