from pathlib import Path
from urllib.request import urlopen
import shutil
import onnxruntime
out=Path('web/dist/licenses');out.mkdir(exist_ok=True)
shutil.copyfile('web/node_modules/@huggingface/transformers/LICENSE',out/'transformers-js-Apache-2.0.txt')
shutil.copyfile(Path(onnxruntime.__file__).parent/'LICENSE',out/'onnxruntime-MIT.txt')
for name,url in {
    'roberta-fairseq-MIT.txt':'https://raw.githubusercontent.com/facebookresearch/fairseq/main/LICENSE',
    'alaska-MIT.txt':'https://raw.githubusercontent.com/merialdo/research.alaska/fb452aef32cd648eae4bcbdc984789b7f6f07960/LICENSE',
}.items():
    with urlopen(url,timeout=30) as response:(out/name).write_bytes(response.read())
print('Copied third-party license texts')
