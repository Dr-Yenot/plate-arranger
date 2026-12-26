# Draws the app icon: blocks in neat rows on a tilted build plate.
# Run from this folder: pip install pillow, then python make_icon.py
from PIL import Image, ImageDraw
S = 1024
im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
d.rounded_rectangle((24, 24, 1000, 1000), 210, fill=(24, 34, 46, 255))
def p(x, y, z=0):  # isometric, unit plate
    return (512 + (x - y) * 400, 640 + (x + y - 1) * 215 - z * 400)
def poly(pts, c): d.polygon([p(*q) for q in pts], fill=c)
poly([(0,1,0),(1,1,0),(1,1,-.09),(0,1,-.09)], (52,66,82,255)); poly([(1,0,0),(1,1,0),(1,1,-.09),(1,0,-.09)], (40,52,66,255))
poly([(0,0),(1,0),(1,1),(0,1)], (92,110,130,255))
for k in range(1, 4):
    d.line([p(k/4,0), p(k/4,1)], fill=(130,150,172,255), width=8); d.line([p(0,k/4), p(1,k/4)], fill=(130,150,172,255), width=8)
def cube(x, y, s, h, top, left, right):
    poly([(x,y+s,0),(x+s,y+s,0),(x+s,y+s,h),(x,y+s,h)], left); poly([(x+s,y,0),(x+s,y+s,0),(x+s,y+s,h),(x+s,y,h)], right)
    poly([(x,y,h),(x+s,y,h),(x+s,y+s,h),(x,y+s,h)], top)
g = ((70,226,140,255),(0,174,88,255),(0,132,68,255)); o = ((255,206,110,255),(246,164,50,255),(206,126,24,255))
for x, y, c in ((.1,.1,g),(.56,.1,g),(.1,.56,g),(.56,.56,o)): cube(x, y, .34, .42, *c)
im.resize((256,256), Image.LANCZOS).save("icon.ico", sizes=[(n,n) for n in (16,24,32,48,64,128,256)])
open("icon.rgba","wb").write(im.resize((128,128), Image.LANCZOS).tobytes())
im.resize((256,256), Image.LANCZOS).save("icon.png")
