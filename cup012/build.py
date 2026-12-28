"""Single-file HTML packer. Display frames are from Cycles using the recorded poses."""
import base64,sys
from pathlib import Path
here=Path(__file__).parent
zipfile=here/'results/Cup-S1.zip'
html=(here/'lab.html').read_text(encoding='utf8').replace('__SCRIPT__',(here/'lab.js').read_text(encoding='utf8')).replace('__ZIP__',base64.b64encode(zipfile.read_bytes()).decode()).replace('__DATA__',Path(sys.argv[1]).read_text(encoding='utf8'))
assert all(k not in html for k in ('__DATA__','__ZIP__','__SCRIPT__','/mnt/sfs','/opt/explorations','file:///','codex://'))
(here/'Cup-Lab.html').write_text(html,encoding='utf8',newline='\n')
print(len(html))
