"""Gzip + base64 frames.bin into frames.gz.txt (the artifact host refuses .bin files)."""
import gzip, base64, sys
src, dst = sys.argv[1], sys.argv[2]
open(dst, 'w').write(base64.b64encode(gzip.compress(open(src, 'rb').read(), 9)).decode())
print('wrote', dst)
