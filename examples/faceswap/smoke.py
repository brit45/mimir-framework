import os, subprocess, tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[2]
env=dict(os.environ,OMP_NUM_THREADS='1',MIMIR_RUNTIME='cpu',MIMIR_DISABLE_ROCM='1',MIMIR_DISABLE_CUDA='1',MIMIR_DISABLE_OPENCL='1',MIMIR_DISABLE_VULKAN='1',MIMIR_RUNTIME_AUTOTUNE='0')
def run(args):
 p=subprocess.run(['./bin/mimir','--lua',*args],cwd=root,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
 assert p.returncode==0,p.stdout
 return p.stdout
with tempfile.TemporaryDirectory(prefix='faceswap-') as directory:
 w=Path(directory)
 (w/'init.lua').write_text('''local cfg=assert(Mimir.Architectures.default_config("vae_conv"))
cfg.image_w=32;cfg.image_h=32;cfg.image_c=3;cfg.base_channels=1
cfg.latent_w=8;cfg.latent_h=8;cfg.latent_c=2;cfg.latent_dim=128
cfg.resnet=false;cfg.attention=false;cfg.text_cond=false
cfg.enc_norm="none";cfg.dec_norm="none";cfg.stochastic_latent=false
assert(Mimir.Model.create("vae_conv",cfg))
assert(Mimir.Model.allocate_params())
assert(Mimir.Model.init_weights("xavier",42))
assert(Mimir.Serialization.save("'''+str(w/'checkpoint')+'''","raw_folder",{save_optimizer=false,save_tokenizer=false,save_encoder=false}))
''')
 run([str(w/'init.lua')])
 (w/'source.ppm').write_bytes(b'P6\n# source\n16 16\n255\n'+bytes([220,80,40])*256)
 pixels=bytes([10,32,35])*1024
 (w/'target.ppm').write_bytes(b'P6\n32 32\n255\n'+pixels)
 log=run(['examples/faceswap/faceswap.lua','--','--checkpoint',str(w/'checkpoint'),'--source',str(w/'source.ppm'),'--target',str(w/'target.ppm'),'--source-box','0,0,16,16','--target-box','8,8,16,16','--output',str(w/'out.ppm')])
 assert 'FACESWAP_OK' in log,log
 out=(w/'out.ppm').read_bytes().split(b'\n',3)[3]
 assert len(out)==len(pixels)
 assert out!=pixels
 for y in range(32):
  for x in range(32):
   if not (8<=x<24 and 8<=y<24):
    i=(y*32+x)*3
    assert out[i:i+3]==pixels[i:i+3]
 print('FACESWAP_NATIVE_SMOKE_OK: native checkpoint, encoder/decoder, changed face, unchanged exterior')
