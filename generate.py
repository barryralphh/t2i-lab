import argparse, torch
from diffusers import StableDiffusionPipeline, AutoencoderTiny, LCMScheduler
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('prompt', nargs='?', default='a red fox sitting in a snowy forest, sharp focus, detailed fur')
p.add_argument('--size', type=int, default=384)
p.add_argument('--steps', type=int, default=5)
p.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float32'])
p.add_argument('--lora', help='your own trained LoRA file')
p.add_argument('--seed', type=int, default=7)
a = p.parse_args()
dtype = getattr(torch, a.dtype)

vae = AutoencoderTiny.from_pretrained('model/taesd', torch_dtype=dtype)
pipe = StableDiffusionPipeline.from_pretrained('model/base', vae=vae, variant='fp16', torch_dtype=dtype, safety_checker=None, feature_extractor=None, requires_safety_checker=False)
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe.load_lora_weights('model/lcm', weight_name='pytorch_lora_weights.safetensors', adapter_name='lcm')
if a.lora:
    pipe.load_lora_weights(a.lora, adapter_name='mine')
    pipe.set_adapters(['lcm', 'mine'])

img = pipe(a.prompt, num_inference_steps=a.steps, guidance_scale=1.5, height=a.size, width=a.size, generator=torch.Generator().manual_seed(a.seed)).images[0]
img.save('out.png')
img.resize((1080, 1080), Image.LANCZOS).save('out_1080.png')
