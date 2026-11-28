"""Continue dependent GPU jobs only after all comparison checkpoints finish."""
import subprocess
import sys
import time
from pathlib import Path

while not all((Path('experiments/controlled-v1')/f'{arm}-{seed}'/'complete.json').exists() for seed in [17,41,73] for arm in ['roberta','ditto']):
    time.sleep(20)
for command in [['scripts/train_identifier.py'],['scripts/evaluate_controlled.py']]:
    print('Starting '+str(command),flush=True)
    subprocess.run([sys.executable,'-u',*command],check=True)
print('All controlled neural comparisons completed.',flush=True)
