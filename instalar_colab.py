"""Instala em um único pip, preservando as versões do núcleo GPU do Colab."""
from pathlib import Path
import importlib.metadata as md
import subprocess,sys
ROOT=Path(__file__).resolve().parent
core=['torch','torchvision','tensorflow','keras','numpy']
lines=[]
for name in core:
    try: lines.append(f'{name}=={md.version(name)}')
    except md.PackageNotFoundError: raise SystemExit(f'Runtime Colab sem {name}; use um runtime GPU padrão compatível.')
for d in md.distributions():
    name=d.metadata.get('Name','')
    if name.lower().startswith(('nvidia-','cuda-','triton')):
        lines.append(f'{name}=={d.version}')
constraints=ROOT/'constraints_runtime.txt'
constraints.write_text('\n'.join(sorted(set(lines)))+'\n')
print('Versões preservadas:', lines[:5],flush=True)
subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--upgrade-strategy','only-if-needed','-c',str(constraints),'-r',str(ROOT/'requirements_colab.txt')],check=True)
print('Instalação concluída. Execute o teste de imports em um processo novo.')
