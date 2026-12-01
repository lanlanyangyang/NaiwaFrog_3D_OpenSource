"""Rebuild the campus Naiwa actor with Blender 5.2 in background mode."""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.kdtree import KDTree

OUT = Path(__file__).resolve().parent/"第九版"
if "--out" in sys.argv:
    OUT = Path(sys.argv[sys.argv.index("--out")+1]).resolve()
protected=Path(sys.argv[sys.argv.index("--protected-glb")+1]) if "--protected-glb" in sys.argv else None
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pose_normals import accessor, bake, split_glb
OUT.mkdir(parents=True,exist_ok=True)
V = Vector
PI = math.pi
TAU = math.tau
sin, cos = math.sin, math.cos
FPS = 24
CLIPS = {"idle": 72, "walk": 24, "run": 12, "stifle": 64, "laugh": 336, "stumble": 129, "palm_fist": 64}
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = FPS
run_joint_keys=tuple(f"RunJoint{i}" for i in range(CLIPS["run"]))
open_laugh_elbows=False
timed_sleeve=False
laugh_arm_keys=("LaughArmSmoothUp","LaughArmSmooth","LaughArmSmoothDown")


def smooth(x):
    x = max(0., min(1., x))
    return x*x*(3-2*x)


def rgb(h):
    def linear(v):
        return ((v+.055)/1.055)**2.4 if v > .04045 else v/12.92
    return V([linear(int(h[i:i+2], 16)/255) for i in (0, 2, 4)])


yellow, cream, brown = map(rgb, ("EEB232", "EAD09E", "604928"))
gold, crown_color, belly_shadow = map(rgb, ("DE982E","F3CE3A","DAB783"))
green, black, lip, cavity, teeth, tongue = map(rgb, ("76943D", "140F0A", "6B4520", "2A1114", "F6E8CE", "BE7D78"))
blush_color=rgb("D93C59")
hips = V((0, .018, .475))
chest = V((0, .012, .985))
neck = V((0, -.025, 1.292))
origins = {"hips": (hips, None), "chest": (chest, "hips"), "head": (neck, "chest")}
for side, s in (("L", 1), ("R", -1)):
    for label, co, parent in (
        ("thigh", (.202*s,.026,.49), "hips"),
        ("shin", (.214*s,-.031,.286), "thigh."+side),
        ("foot", (.221*s,.024,.074), "shin."+side),
        ("arm", (.263*s,-.004,1.175), "chest"),
        ("forearm", (.368*s,-.113,.951), "arm."+side),
        ("hand", (.205*s,-.309,.849), "forearm."+side),
    ):
        origins[label+"."+side] = (V(co), parent)


# Authoring landmarks above describe the original gestures. The deform rig
# has its own bind frame and neutral, open arm geometry.
bind_origins=origins.copy()
bind_frames={}
for side,sign in (("L",1),("R",-1)):
    arm,fore,hand=(part+"."+side for part in ("arm","forearm","hand"))
    root,elbow,wrist=(origins[name][0] for name in (arm,fore,hand))
    upper=elbow-root
    lower=wrist-elbow
    upper_dir=V((sign*.61,.015,-.792)).normalized()
    lower_dir=V((sign*.35,-.36,-.865)).normalized()
    open_elbow=root+upper_dir*upper.length
    open_wrist=open_elbow+lower_dir*lower.length
    for name,old,open_,frame in (
        (arm,root,root,upper.rotation_difference(upper_dir)),
        (fore,elbow,open_elbow,lower.rotation_difference(lower_dir)),
        (hand,wrist,open_wrist,V((-.95*sign,-.27,-.08)).rotation_difference(V((sign*.22,-.28,-.93)))),
    ):
        bind_frames[name]=frame
        bind_origins[name]=(open_,origins[name][1])
    for name,axis,length in ((arm,upper_dir,upper.length),(fore,lower_dir,lower.length)):
        helper=name.replace(".","_twist.")
        bind_origins[helper]=(bind_origins[name][0]+axis*length*.45,name)
    bind_origins["elbow."+side]=(open_elbow,arm)


def core_weights(z):
    a = smooth((z-.81)/.40)
    b = smooth((z-1.225)/.135)
    return {"hips": 1-a, "chest": a*(1-b), "head": a*b}


# Height, half width, depth, and forward/backward offset measured from the reference.
profile = [
    (.405,.014,.023,.038), (.432,.137,.128,.037), (.50,.270,.234,.030),
    (.62,.356,.302,.014), (.77,.393,.338,.004), (.89,.392,.332,-.001),
    (1.04,.353,.282,.017), (1.18,.285,.230,.044), (1.28,.217,.200,.040),
    (1.351,.182,.182,.017), (1.385,.170,.182,-.002), (1.423,.172,.184,-.024),
    (1.485,.171,.170,-.040), (1.537,.153,.149,-.044),
    (1.576,.123,.123,-.037), (1.604,.067,.067,-.031), (1.615,.005,.005,-.030),
]


def section(z):
    for i in range(len(profile)-1):
        p, q = profile[i:i+2]
        if z <= q[0]+1e-8:
            prev = profile[max(0, i-1)]
            after = profile[min(len(profile)-1, i+2)]
            dz = q[0]-p[0]
            t = max(0, (z-p[0])/dz)
            return [(1-3*t*t+2*t**3)*p[j]+(3*t*t-2*t**3)*q[j]
                    +(t-2*t*t+t**3)*dz*(q[j]-prev[j])/(q[0]-prev[0])
                    +(t**3-t*t)*dz*(after[j]-p[j])/(after[0]-p[0]) for j in (1,2,3)]
    return profile[-1][1:]


verts, faces, colors, weights = [], [], [], []
states = {}
state = "Basis"


def vertex(p, color, weight):
    index = len(verts)
    verts.append(tuple(p))
    if state == "Basis":
        colors.append((*color, 1.))
        weights.append({weight: 1.} if isinstance(weight, str) else weight)
    return index


def quad(a,b,c,d):
    if state == "Basis":
        faces.append((a,b,c,d))


def connect(rows, wrap=True):
    for lo, hi in zip(rows, rows[1:]):
        for i in range(len(lo) if wrap else len(lo)-1):
            j = (i+1) % len(lo)
            quad(lo[i], lo[j], hi[j], hi[i])


mouth_z = 1.424
shoulders = {}
hip_openings = {}
joint_strips = []
upper_arm_rings = []
forearm_fill = {}
knee_rings = []


def coat(z):
    return gold.lerp(yellow,smooth((z-.49)/.63)).lerp(crown_color,smooth((z-1.35)/.25))


def pursed_lip(a):
    # A shallow central arch with the same small downturn at both corners.
    u=min(abs(a)/.45,1.)
    return mouth_z-.015-.002*u*u-.010*u**4


def lips(a):
    # Corners stretch sideways as the jaw drops. Closed lips taper to points.
    if state=="Stifle":
        crease=pursed_lip(a)
        return crease,crease
    w = max(0., 1-(abs(a)/(.80 if state=="Laugh" else .56))**2)
    if state=="Laugh":
        return mouth_z+.027*w**.58, mouth_z-.140*w**1.36
    return mouth_z+.003*w, mouth_z-.0023*w


def surface(a, z, offset=0.):
    rx, ry, cy = section(z)
    muzzle=.013*math.exp(-((z-1.431)/.030)**2-(a/.73)**4)
    chin=.006*math.exp(-((z-1.399)/.023)**2-(a/.67)**4)
    p=V(((rx+offset)*sin(a), cy-(ry+offset)*cos(a)-muzzle-chin, z))
    if state=="Stifle" and 1.23<z<1.53 and abs(a)<2.6:
        # Solve one continuous outer surface so cheek-to-chin highlights
        # remain smooth when seen from the side or below.
        r=math.hypot(p.x,p.y-cy)
        dx,dy=p.x/r,(p.y-cy)/r
        fields=[]
        for x,y,h,w,d,v in ((.120,-.131,1.394,.121,.116,.104),
                (-.120,-.131,1.394,.121,.116,.104),(0,-.139,1.352,.141,.105,.093)):
            fields.append(((dx/w)**2+(dy/d)**2,dx*x/w**2+dy*(y-cy)/d**2,
                           (x/w)**2+((y-cy)/d)**2+((z-h)/v)**2,v))
        lo,hi=r,r+.20
        for _ in range(17):
            q=(lo+hi)*.5
            dist=q-r
            for aa,b,c,v in fields:
                ell=v*(math.sqrt(max(0.,aa*q*q-2*b*q+c))-1.)-offset
                dist=min(dist,ell)-max(.025-abs(dist-ell),0.)**2/.100
            if dist<0: lo=q
            else: hi=q
        p.x=dx*lo
        p.y=cy+dy*lo
    return p


def body():
    # Two continuous half surfaces leave a real opening between the lips.
    angles = [-PI+TAU*i/160 for i in range(160)]
    shoulder_bottom,shoulder_top=76,94
    shoulder_edges=((-1,30,50),(1,110,130))
    orbit=surface(.61,1.511,.001)+V((-.004,.007,-.003))
    for upper, z0, z1, count in ((False,.405,mouth_z,108),(True,mouth_z,1.615,32)):
        rows = []
        # Close sampling on both sides gives the touching lips matching
        # tangents while still allowing them to open independently for laughter.
        levels=[0,.035,*range(1,count+1)] if upper else [*range(count),count-.035,count]
        for k in levels:
            rest = z0+(z1-z0)*k/count
            row = []
            for i,a in enumerate(angles):
                # The mouth opens only between its corners. A shared skin
                # ring outside that arc keeps the cheek normals continuous.
                if upper and k==0 and abs(a)>.845:
                    row.append(lower_lip[i])
                    continue
                top, bottom = lips(a)
                falloff = max(0., 1-abs(rest-mouth_z)/(.095 if upper else .215))**1.4
                z = rest + ((top if upper else bottom)-mouth_z)*falloff
                p = surface(a,z)
                if state!="Stifle" and 1.44<z<1.58 and .11<abs(a)<1.26:
                    # Broad cheek support tapers to zero slope around the globe.
                    dx,dy,dz=abs(p.x)-orbit.x,p.y-orbit.y,z-orbit.z
                    r2=(dx*dx+dy*dy)/.078**2+(dz/.068)**2
                    p+=V((sin(a),-cos(a),0.))*(.030*max(0.,1-r2)**3)
                # The soft-edged belly is pigment in the body's vertices. It
                # shares every deforming triangle and cannot flicker or detach.
                patch=((rest-.902)/.261)**2+(a/(1.12*(1-.13*(rest-.902)/.261)))**2
                fleck=.008*sin(17*a+37*rest)*cos(23*a-54*rest)
                belly=belly_shadow.lerp(cream,smooth((rest-.62)/.47))
                shade=coat(rest).lerp(belly,1-smooth((patch-.937+fleck)/.135))
                binding=core_weights(rest)
                pelvis=.34*smooth((.66-rest)/.16)*smooth((abs(p.x)-.065)/.12)
                if pelvis:
                    binding={k:w*(1-pelvis) for k,w in binding.items()}
                    binding["thigh."+("L" if p.x>0 else "R")]=pelvis
                row.append(vertex(p,shade,binding))
            rows.append(row)
        if upper:
            upper_lip=rows[0]
            connect(rows)
        else:
            lower_lip=rows[-1]
            for k in range(len(rows)-1):
                for i in range(160):
                    if (shoulder_bottom<=k<shoulder_top and any(lo<=i<hi for _,lo,hi in shoulder_edges)) or (3<=k<21 and (23<=i<57 or 103<=i<137)):
                        continue
                    j=(i+1)%160
                    quad(rows[k][i],rows[k][j],rows[k+1][j],rows[k+1][i])
            for sign,lo,hi in shoulder_edges:
                bottom,top=shoulder_bottom,shoulder_top
                shoulders[sign]=(rows[bottom][lo:hi]+[rows[k][hi] for k in range(bottom,top)]
                    +[rows[top][i] for i in range(hi,lo,-1)]+[rows[k][lo] for k in range(top,bottom,-1)])
            for s,lo in ((-1,23),(1,103)):
                hi=lo+34
                hip_openings[s]=(rows[3][lo:hi]+[rows[k][hi] for k in range(3,21)]
                    +[rows[21][i] for i in range(hi,lo,-1)]+[rows[k][lo] for k in range(21,3,-1)])
        if state=="Basis":
            faces.append(tuple(rows[-1] if upper else reversed(rows[0])))
    # Recessed oral cavity. Rim, gum, separate teeth and tongue deform along
    # with its lips, including the almost completely closed resting mouth.
    mouth_columns=[i for i,a in enumerate(angles) if abs(a)<.845]
    rows = []
    for k in range(9):
        t = k/8
        row = []
        for i in mouth_columns:
            a = angles[i]
            top, bot = lips(a)
            z = bot+(top-bot)*t
            p = surface(a,z,-.0011-.0024*(abs(a)/.845)**6)
            depth=(top-bot)*.53*sin(PI*t)*max(0,1-(a/.845)**2)
            p.y += depth+(.055 if state=="Stifle" else 0.)
            lining=.40*abs(2*t-1)**5
            shade=cavity.lerp(lip,lining).lerp(coat(z),.65*(1-smooth((.845-abs(a))/.14)))
            row.append(vertex(p,shade,"head"))
        rows.append(row)
    connect(rows,False)
    # Join the inner wall to the exact exterior lip vertices, closing the
    # recess at every frame while keeping the dark end points below the skin.
    connect([[lower_lip[i] for i in mouth_columns],rows[0]],False)
    connect([rows[-1],[upper_lip[i] for i in mouth_columns]],False)
    for upper,span in ((True,.69),(False,.55)):
        rows=[]
        for k in range(7):
            row=[]
            for j in range(93):
                a=span*(j/46-1)
                top,bot=lips(a)
                gap=top-bot
                wave=(.5+.5*cos(PI*a/.074))**.30
                edge=max(0,1-(j/46-1)**4)**.75
                if upper:
                    t=.962-k/6*edge*(.077+.058*wave)
                else:
                    t=.032+k/6*edge*(.033+.021*wave+.085*(abs(a)/span)**4)
                z=bot+gap*t
                p=surface(a,z)
                p.y+=.065 if state=="Stifle" else .0105
                p.y-=.004*edge*sin(PI*k/6)*wave
                shade=teeth.lerp(tongue,.28*(1-k/6)**3+.13*(1-wave))
                row.append(vertex(p,shade,"head"))
            rows.append(row)
        connect(rows[::-1] if upper else rows,False)
    top,bot=lips(0.)
    p=surface(0,bot+(top-bot)*.14)
    p.y+=.085 if state=="Stifle" else .021
    ellipsoid(p,(.058,.019,(top-bot)*.064),tongue,"head",0,30)


def ellipsoid(center, radii, color, weight, yaw=0., seg=28):
    rows=[]
    for k in range(17):
        lat = -PI/2 + PI*k/16
        row=[]
        for j in range(seg):
            a=TAU*j/seg
            x,y=cos(lat)*cos(a)*radii[0],cos(lat)*sin(a)*radii[1]
            p=V((center[0]+cos(yaw)*x-sin(yaw)*y, center[1]+sin(yaw)*x+cos(yaw)*y, center[2]+sin(lat)*radii[2]))
            row.append(vertex(p,color,weight))
        rows.append(row)
    connect(rows)


def tube(points, radii, shades, bindings, sides=24, shoulder=0, hip=0, round_end=False):
    # Tangent-aligned rings, consistently oriented around the same side axis.
    points=list(map(V,points))
    # Interpolate the silhouette along each tube, including color and skin weights.
    samples=[]
    for i in range(len(points)-1):
        p0,p1,p2,p3=[points[min(len(points)-1,max(0,j))] for j in (i-1,i,i+1,i+2)]
        rr=[radii[min(len(radii)-1,max(0,j))] for j in (i-1,i,i+1,i+2)]
        b1,b2=[{b:1.} if isinstance(b,str) else b for b in bindings[i:i+2]]
        for j in range(3):
            t=j/3
            def curve(a,b,c,d):
                return b+.5*t*((c-a)+t*((2*a-5*b+4*c-d)+t*(3*b-3*c+d-a)))
            samples.append((curve(p0,p1,p2,p3),curve(*rr),shades[i].lerp(shades[i+1],t),
                            {key:b1.get(key,0)*(1-t)+b2.get(key,0)*t for key in b1.keys()|b2.keys()}))
    samples.append((points[-1],radii[-1],shades[-1],bindings[-1]))
    points,radii,shades,bindings=zip(*samples)
    if shoulder:
        sides=len(shoulders[shoulder])
    if hip:
        sides=len(hip_openings[hip])
    rows=[]
    axis=V((1,0,0))
    for i,p in enumerate(points):
        tangent=(points[min(i+1,len(points)-1)]-points[max(0,i-1)]).normalized()
        if i==0 and abs(tangent.dot(axis))>.91:
            axis=V((0,0,1))
        axis=(axis-tangent*tangent.dot(axis)).normalized()
        cross=tangent.cross(axis)
        rx,ry=radii[i] if isinstance(radii[i],tuple) else (radii[i],radii[i])
        row=[]
        for j in range(sides):
            angle=TAU*j/sides
            radius=axis*(rx*cos(angle))+cross*(ry*sin(angle))
            if shoulder:
                # Filling the biceps does not need to thicken the posterior
                # root where the elbow folds back into the seam.
                root_fade=1-smooth((i-4)/9)
                radius-=radius.normalized()*.013*root_fade*smooth((radius.y-.016)/.062)
            row.append(vertex(p+radius,shades[i],bindings[i]))
            if shoulder and state=="Basis" and 6<i<18:
                station=i//3
                band=(0.,.0055,.007,.0035,0.)
                blend=smooth((i%3)/3.)
                add=band[station-2]+(band[station-1]-band[station-2])*blend
                forearm_fill[row[-1]]=tuple(radius.normalized()*add)
        rows.append(row)
    if shoulder or hip:
        border=shoulders[shoulder] if shoulder else hip_openings[hip]
        if shoulder and state=="Basis":
            upper_arm_rings.append(rows)
        ring=rows[6 if hip else 0]
        # The shoulder is sewn directly into the side of the torso. Match
        # the phases of both boundary loops before interpolating the bridge.
        distances=[sum((V(verts[border[i]])-V(verts[ring[(i+j)%sides]])).length_squared
                       for i in range(0,sides,4)) for j in range(sides)]
        start=distances.index(min(distances))
        ring=ring[start:]+ring[:start]
        bridge=[border]
        for t in (.18,.38,.62,.82):
            row=[]
            for i,j in zip(border,ring):
                base, distal=V(verts[i]),V(verts[j])
                upper=smooth((base.z-1.085)/.14)
                p=base.lerp(distal,t)
                if hip:
                    p.x+=hip*.016*sin(PI*t)
                    side="L" if hip==1 else "R"
                    entry=.34*smooth((.66-base.z)/.16)*smooth((abs(base.x)-.065)/.12)
                    flex=entry+(1-entry)*t
                    binding={"hips":1-flex, "thigh."+side:flex}
                else:
                    p.x+=shoulder*(.008+.027*upper)*sin(PI*t)
                    p.z+=.018*upper*sin(PI*t)
                    side="L" if shoulder==1 else "R"
                    binding={key:w*(1-t) for key,w in core_weights(base.z).items()}
                    binding["arm."+side]=t
                row.append(vertex(p,coat(p.z),binding))
            bridge.append(row)
        connect(bridge+[ring])
        if state=="Basis":
            last=21 if hip else 8
            active=rows[6 if hip else 0:last+2]
            joint_strips.append((bool(hip),bridge+[r[start:]+r[:start] for r in active]))
    connect(rows[6:] if hip else rows)
    if state=="Basis" and not shoulder and not hip:
        faces.append(tuple(reversed(rows[0])))
    if round_end:
        # Continue the last cross section around a hemispherical fingertip.
        tip=points[-1]
        rim=rows[-1]
        for latitude in (PI/8,PI/4,3*PI/8):
            center=tip+tangent*(rx*sin(latitude))
            row=[vertex(center+(V(verts[i])-tip)*cos(latitude),shades[-1],bindings[-1])
                 for i in rows[-1]]
            connect([rim,row])
            rim=row
        pole=vertex(tip+tangent*rx,shades[-1],bindings[-1])
        if state=="Basis":
            faces.extend((rim[j],rim[(j+1)%sides],pole) for j in range(sides))
    elif state=="Basis":
        faces.append(tuple(rows[-1]))
    return rows


blush_mid={}
def cheek_blush():
    # Use a translucent, feathered patch on top of the unchanged skin.
    global blush_faces
    start=len(faces)
    for side in (-1,1):
        rings=[]
        for i in range(13):
            radius=(i+.002)/12.002
            row=[]
            for j in range(56):
                angle=TAU*j/56
                def on_cheek(scale,clearance):
                    a=side*.82+.32*radius*scale*cos(angle)
                    h=1.455+.023*radius*scale*sin(angle)
                    top,_=lips(a)
                    h+=(top-mouth_z)*max(0.,1-abs(h-mouth_z)/.095)**1.4
                    return surface(a,h,clearance)
                showing=state=="Stifle"
                p=on_cheek(1. if showing else .001,.00145 if showing else -.001)
                n=vertex(p,blush_color,"head")
                if state=="Basis":
                    colors[n]=(*blush_color,.86*(1-smooth(radius)))
                    blush_mid[n]=on_cheek(.5005,.0016)
                elif showing:
                    blush_mid[n]=(blush_mid[n]+on_cheek(.5005,.0016))*.5
                row.append(n)
            rings.append(row)
        connect(rings[::-1])
        if state=="Basis":
            faces.append(tuple(rings[0]))
    if state=="Basis":
        blush_faces=range(start,len(faces))


def eye_opening(x):
    edge=math.sqrt(max(0.,1-x*x))
    mid=1.500+.006*x+.0008*edge
    return mid-.003*edge,mid+.0135*edge


eye_grids=[]

def face():
    # The pressed lips form a single line on the swollen chin. The closed
    # shape has no exposed cavity, teeth or overlapping lip edges.
    sealed=[]
    for row in range(3):
        line=[]
        for j in range(65):
            t=j/64
            a=(2*t-1)*.45
            z=pursed_lip(a)+(row-1)*.00165*sin(PI*t)**.62
            depth=.0017 if state=="Stifle" else (-.08 if state=="Laugh" else -.008)
            line.append(vertex(surface(a,z,depth),lip.lerp(cavity,.72),"head"))
        sealed.append(line)
    connect(sealed,False)
    eye_start=len(verts)
    pressed=state=="Stifle"
    for s in (-1,1):
        yaw=s*.61
        base=surface(yaw,1.511,.001)
        # The eyeball center is invariant under expression changes.
        rx,ry,cy=section(1.511)
        center=V((rx*sin(yaw),cy-ry*cos(yaw)-.007,1.512))
        # Both pupils face the same distant point in head space, including
        # when a raised cheek narrows the lids. The sockets stay on the skull.
        gaze=(V((0.,-4.,center.z))-center).normalized()
        gaze_right=V((-gaze.y,gaze.x,0.))
        inner_x,outer_x=sin(yaw-.265),sin(yaw+.265)
        lid_mid_x=(inner_x+outer_x)*.5
        lid_half_width=(outer_x-inner_x)*.5
        head_radius=section(1.505)[0]
        rows=[]
        if state=="Basis":eye_grids.append(len(verts))
        for k in range(41):
            lat=-PI/2+PI*k/40
            row=[]
            for j in range(80):
                az=TAU*j/80
                x,y,z=cos(lat)*cos(az),-cos(lat)*sin(az),sin(lat)
                p=center+gaze_right*(.042*x)+gaze*(.040*y)
                p.z+=.042*z
                if state in ("Laugh","Blink") and y>0.:
                    # The lids cover most of the cornea. Keep hidden iris
                    # samples behind the moving lid edge during interpolation.
                    pole=math.sqrt(max(0.,1-x*x))
                    theta=math.atan2(z,y)
                    low,high=(.36,.72) if state=="Laugh" else (.07,.075)
                    folded=min(high,max(low,theta))+.22*(theta-min(high,max(low,theta)))
                    p=center+gaze_right*(.042*x)+gaze*(.040*pole*cos(folded))
                    p.z+=.042*pole*sin(folded)
                sclera=green.lerp(cream,.16+.15*max(0,z))
                pupil=(x/.55)**2+((z+.035)/.60)**2
                shade=sclera.lerp(black,1-smooth((pupil-.90)/.21)) if y>0 else sclera
                glint=((x+.13)/.061)**2+((z-.14)/.061)**2
                if y>.6 and glint<1.:
                    shade=shade.lerp(cream,.52*(1-glint))
                row.append(vertex(p,shade,"head"))
            rows.append(row)
        connect(rows)
        pts=[surface(yaw+s*(i/10-.5)*.46,1.494+.008*(i/10)+.007*sin(PI*i/10),-.023) for i in range(11)]
        tube(pts,[.001+.0048*sin(PI*i/10) for i in range(11)],
             [lip.lerp(yellow,.84)]*11,["head"]*11,12)
        crease=[surface(yaw+s*(i/10-.5)*.50,1.498+.012*(i/10)+.008*sin(PI*i/10),-.024) for i in range(11)]
        tube(crease,[.0008+.0032*sin(PI*i/10) for i in range(11)],[lip]*11,["head"]*11,12)
        lid=[]
        for k in range(13):
            row=[]
            for j in range(49):
                x=j/24-1.
                a=yaw+s*x*.265
                low,high=eye_opening(x)
                edge=math.sqrt(max(0.,1-x*x))
                if k<=6:
                    u=k/6
                    z=low-(1-u)*.025*edge
                    bump=-.007*(1-u)**2+.0011*u+.003*sin(PI*u)*edge
                    shade=coat(z).lerp(brown,(.11+.61*u**.65)*edge)
                else:
                    u=(k-7)/5
                    z=high+u*.013*edge
                    bump=.0008*(1-u)+.0007*sin(PI*u)*edge-.0035*u
                    shade=coat(z).lerp(lip,(1-smooth(u/.50))*.78*edge)
                bump-=.002*(1-edge)**4
                q=surface(a,z,-.032)
                row.append(vertex(q,shade,"head"))
            lid.append(row)
        connect(lid[:7],False)
        connect(lid[7:],False)
        low,high={"Laugh":(.36,.72),"Blink":(.07,.075),"Stifle":(-.14,.28)}.get(state,(-1.30,1.17))
        for upper in (False,True):
            hood=[]
            for k in range(11):
                u=k/10
                at_edge=1-u if upper else u
                row=[]
                for j in range(65):
                    x=-cos(PI*j/64)
                    edge=sin(PI*j/64)
                    arch=.22*edge-.15*x*s if pressed else 0.
                    radius=(high+arch) if upper else (low+arch)
                    theta=radius+(PI-radius)*u if upper else -PI+(radius+PI)*u
                    p=center+gaze_right*(.044*x)+gaze*(.042*edge*cos(theta))
                    p.z+=.044*edge*sin(theta)
                    shade=coat(p.z).lerp(lip,.20*edge*at_edge**8)
                    row.append(vertex(p,shade,"head"))
                hood.append(row)
            connect(hood,False)
    return slice(eye_start,len(verts))



def limbs():
    for side,s in (("L",1),("R",-1)):
        arm,fore,hand=(x+"."+side for x in ("arm","forearm","hand"))
        thigh,shin,foot=(x+"."+side for x in ("thigh","shin","foot"))
        def spread(coords):
            return [(s*x,y,z) for x,y,z in coords]
        shoulder,elbow,wrist=(bind_origins[k][0] for k in (arm,fore,hand))
        arm_twist,fore_twist=(k.replace(".","_twist.") for k in (arm,fore))
        arm_axis=(elbow-shoulder).normalized()
        fore_axis=(wrist-elbow).normalized()
        tube([shoulder+arm_axis*.095,shoulder.lerp(elbow,.54),shoulder.lerp(elbow,.80),
              elbow,elbow.lerp(wrist,.27),elbow.lerp(wrist,.63),wrist,wrist+fore_axis*.03],
             [.094,.092,.086,.080,.079,.074,.056,.035],
             [coat(1.10),coat(1.05),coat(.99),yellow,yellow,yellow.lerp(brown,.18),brown.lerp(yellow,.10),brown],
             [{arm:.78,arm_twist:.22},{arm:.43,arm_twist:.57},{arm:.32,arm_twist:.68},
              "elbow."+side,{fore:.24,fore_twist:.76},
              {fore:.36,fore_twist:.64},{fore:.28,fore_twist:.17,hand:.55},hand],shoulder=s)
        # A shallow bowl on +Y faces the belly, with a smooth convex back on -Y.
        palm_start=len(verts)
        ellipsoid((s*.167,-.337,.849),(.061,.029,.057),brown,hand)
        for i in range(palm_start,len(verts)):
            x,y,z=verts[i]
            inward=smooth((y+.348)/.040)
            hollow=math.exp(-((abs(x)-.164)/.028)**2-((z-.849)/.032)**2)
            verts[i]=(x,y-.012*inward*hollow,z)
        for f in range(4):
            zz=.805+f*.026
            end=.050+abs(f-1.45)*.018
            drop=(3-f)*.0055
            fan=(f-1.5)*.004
            stations=(0.,.25,.50,.75,1.)
            path=[(.172+(end-.172)*t,-.343-.015*sin(.74*PI*t),
                   zz+.010-(.020+drop)*t+fan*t*t) for t in stations]
            if state=="PalmFist":
                if side=="L":
                    close=(1.5-f)*.0055
                    path=[(.172+(end-.180)*t,-.343-.009*sin(.80*PI*t),
                           zz+.011+(.002+close)*t+fan*t*t) for t in stations]
                else:
                    # Curl around the palm with a visible knuckle and tucked tip.
                    close=(1.5-f)*.004
                    path=[(.172,-.332,zz+.011),(.155,-.355,zz+.009+.5*close),(.137,-.354,zz+.006+close),
                          (.139,-.333,zz+.004+close),(.151,-.326,zz+.001+close)]
            tube(spread(path),
                 [.016,.0155,.0145,.013,.0115],[brown]*5,[hand]*5,16,round_end=True)
        thumb=[(.184,-.345,.872),(.159,-.356,.900),(.133,-.359,.924),(.116,-.353,.936)]
        if state=="PalmFist":
            thumb=([(.185,-.335,.875),(.167,-.348,.902),(.155,-.349,.925),(.145,-.346,.940)]
                   if side=="L" else [(.185,-.342,.876),(.163,-.365,.886),(.145,-.372,.876),(.142,-.366,.852)])
        tube(spread(thumb),
             [.021,.0185,.015,.012],[brown]*4,[hand]*4,16,round_end=True)
        hand_origin=origins[hand][0]
        hand_frame=bind_frames[hand]
        for i in range(palm_start,len(verts)):
            verts[i]=tuple(wrist+hand_frame@(V(verts[i])-hand_origin))
        leg_rows=tube(spread([(.195,.025,.538),(.202,.024,.502),(.207,.013,.443),(.212,-.004,.366),
                     (.215,-.012,.286),(.217,-.009,.240),(.219,.003,.173),(.221,.021,.100),(.221,.024,.070)]),
             [.065,.099,.111,.105,.085,.072,.055,.032,.037],
             [coat(.58),coat(.55),gold,gold,gold.lerp(brown,.08),gold.lerp(brown,.20),gold.lerp(brown,.48),brown.lerp(yellow,.06),brown],
             [{"hips":.8,thigh:.2},{"hips":.35,thigh:.65},thigh,thigh,{thigh:.5,shin:.5},shin,shin,shin,{shin:.3,foot:.7}],hip=s)
        if state=="Basis":
            knee_rings.append(leg_rows)
        ellipsoid((s*.22,-.046,.050),(.076,.132,.044),brown,foot,s*.14)
        for i in range(3):
            ellipsoid((s*(.22+(i-1)*.041),-.132+.009*abs(i-1),.035),
                      (.026,.063-.008*abs(i-1),.028),brown,foot,s*(.12+(i-1)*.14),24)
    tail=[(0,.19,.62),(0,.245,.604),(0,.318,.573),(0,.375,.546),(0,.41,.536),(0,.422,.539)]
    if state=="TailTuck":
        # Sideways flex keeps the spine of the tail off the ground when supine.
        tail=[(0,.19,.62),(.024,.224,.604),(.091,.249,.573),(.151,.254,.546),(.187,.251,.536),(.199,.247,.539)]
    tube(tail,
         [.080,.076,.062,.040,.017,.004],[yellow,yellow,yellow.lerp(brown,.2),brown.lerp(yellow,.25),brown,brown],["hips"]*6)


for state in ("Basis","Laugh","Stifle","Blink","TailTuck","PalmFist"):
    verts=[]
    body()
    eyes=face()
    cheek_blush()
    limbs()
    states[state]=verts
base=np.asarray(states["Basis"])
# Give the eyelids their own timing so the mouth can stay open as the head
# tips back and the eyes open for the next breath.
smile_eyes=base.copy()
smile_eyes[eyes]=states["Laugh"][eyes]
states["LaughSquint"]=smile_eyes
states["Laugh"][eyes]=states["Basis"][eyes]
# A linear chord cuts through a rounded cheek at half inflation. A single
# corrective keeps the pigments on the skin as the expression blends.
ease=base.copy()
for n,point in blush_mid.items():
    ease[n]+=np.asarray(point)-.5*(base[n]+np.asarray(states["Stifle"][n]))
states["BlushEase"]=ease
# Retain the original morph target indices for campus GLB consumers.
palm_fist_shape=states.pop("PalmFist")


def relax_shoulders(coords, influence, passes, steps=(1.,)):
    """Relax the connected shoulder and arm rings without opening the seam."""
    edges=set()
    for poly in faces:
        for a,b in zip(poly,poly[1:]+poly[:1]):
            if influence[a]>0:
                edges.add((a,b))
            if influence[b]>0:
                edges.add((b,a))
    a,b=np.asarray(sorted(edges)).T
    count=np.bincount(a,minlength=len(coords))
    ids=np.flatnonzero(count)
    amount=influence[ids,None]
    fixed=coords.copy()
    for _ in range(passes):
        for step in steps:
            mean=np.stack([np.bincount(a,weights=fixed[b,k],minlength=len(coords))[ids]/count[ids] for k in range(3)],axis=1)
            fixed[ids]+=step*amount*(mean-fixed[ids])
    return fixed-coords


influence=np.array([.64*smooth((z-1.01)/.07)*smooth((1.31-z)/.06) if abs(x)>.15 else 0. for x,y,z in base])
# Open-bind fingertips reach the height of the thigh. Select the pelvic
# skin by its weights so this relaxation cannot contract a finger ring.
pelvic_skin=np.array([any(n=="hips" or n.startswith(("thigh.","shin.")) for n in bone_weights)
                      for bone_weights in weights])
hips_mask=np.array([.74*smooth((z-.34)/.08)*smooth((.67-z)/.08)*smooth((abs(x)-.045)/.10)
                    for x,y,z in base])*pelvic_skin
delta=relax_shoulders(base,influence,85)+relax_shoulders(base,hips_mask,95)
for name in states:
    states[name]=(np.asarray(states[name])+delta).tolist()
mesh=bpy.data.meshes.new("奶蛙 · 连体蒙皮")
mesh.from_pydata(states["Basis"],[],faces)
mesh.update()
actor=bpy.data.objects.new("奶蛙",mesh)
scene.collection.objects.link(actor)
for poly in mesh.polygons:
    poly.use_smooth=True
attr=mesh.color_attributes.new(name="Skin",type="FLOAT_COLOR",domain="POINT")
attr.data.foreach_set("color",[v for c in colors for v in c])
# Carry a cheek pigment mask on the actual face, so paint follows the
# swollen cheek in-engine without a translucent shell that can self-occlude.
cheeks=np.zeros(len(base),np.float32)
for i,(x,y,z) in enumerate(base[:(108+33)*160]):
    radius=((abs(x)-.118)/.072)**2+((z-1.455)/.029)**2
    cheeks[i]=(1-smooth((radius-.035)/.965))*smooth((-y-.085)/.053)
corners=np.empty(len(mesh.loops),np.int32)
mesh.loops.foreach_get("vertex_index",corners)
paint_uv=mesh.uv_layers.new(name="CheekPigment")
paint_uv.uv.foreach_set("vector",np.column_stack((cheeks[corners],np.full(len(corners),.5,np.float32))).ravel())
material=bpy.data.materials.new("奶蛙 · 原片配色")
material.use_nodes=True
nodes=material.node_tree.nodes
shader=nodes.get("Principled BSDF")
paint=nodes.new("ShaderNodeVertexColor")
paint.layer_name="Skin"
material.node_tree.links.new(paint.outputs["Color"],shader.inputs["Base Color"])
shader.inputs["Roughness"].default_value=.59
shader.inputs["Subsurface Weight"].default_value=.044
shader.inputs["Subsurface Scale"].default_value=.016
actor.data.materials.append(material)
tint=material.copy()
tint.name="奶蛙 · 憋笑红晕"
tint.surface_render_method="BLENDED"
tint.node_tree.links.new(tint.node_tree.nodes[paint.name].outputs["Alpha"],tint.node_tree.nodes[shader.name].inputs["Alpha"])
tint.node_tree.nodes[shader.name].inputs["Subsurface Weight"].default_value=0.
actor.data.materials.append(tint)
for i in blush_faces:
    mesh.polygons[i].material_index=1
for name, coords in states.items():
    key=actor.shape_key_add(name=name)
    if name!="Basis":
        key.data.foreach_set("co",[n for p in coords for n in p])
# Keep four normalized influences after interpolation between sleeve rings.
for i,binding in enumerate(weights):
    strongest=sorted(((n,w) for n,w in binding.items() if w>1e-5),key=lambda x:-x[1])[:4]
    total=sum(w for _,w in strongest)
    weights[i]={name:w/total for name,w in strongest}
groups={name:actor.vertex_groups.new(name=name) for name in bind_origins}
for i, binding in enumerate(weights):
    for name,w in binding.items():
        if w>.00001:
            groups[name].add([i],w,"REPLACE")

armature=bpy.data.armatures.new("奶蛙骨骼")
rig=bpy.data.objects.new("奶蛙动作",armature)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active=rig
rig.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
for name,(origin,parent) in bind_origins.items():
    bone=armature.edit_bones.new(name)
    bone.head=origin
    bone.tail=origin+V((0,.085,0))
    if parent:
        bone.parent=armature.edit_bones[parent]
bpy.ops.object.mode_set(mode="OBJECT")
actor.parent=rig
modifier=actor.modifiers.new("动作骨骼","ARMATURE")
modifier.object=rig
modifier.use_deform_preserve_volume=False
armature.display_type="STICK"
rig.hide_render=False


def rotate(bone,axis,angle):
    rig.pose.bones[bone].rotation_quaternion=Quaternion(axis,angle)


def ik(first,second,third,target,pole,raise_shoulder=0.):
    """Analytic two-link IK in parent space, baked to portable joint rotations."""
    a,b,c=(origins[k][0] for k in (first,second,third))
    ab,bc=(b-a).length,(c-b).length
    if raise_shoulder:
        shift=V((0,0,raise_shoulder))
        a,b,c=a+shift,b+shift,c+shift
        rig.pose.bones[first].location=shift
    axis=(target-a).normalized()
    d=max(abs(ab-bc)+.0001,min((target-a).length,ab+bc-.0001))
    h=(ab*ab-bc*bc+d*d)/(2*d)
    normal=(pole-axis*pole.dot(axis)).normalized()
    elbow=a+axis*h+normal*math.sqrt(max(0,ab*ab-h*h))
    q1=(b-a).rotation_difference(elbow-a)
    q2=(c-b).rotation_difference(a+axis*d-elbow)
    rig.pose.bones[first].rotation_quaternion=q1
    rig.pose.bones[second].rotation_quaternion=q1.inverted()@q2
    return q2


def solve_open_arm_bind(overhead=0.,hinge=0.):
    for side in ("L","R"):
        arm,fore,hand=(part+"."+side for part in ("arm","forearm","hand"))
        first,second,wrist=(rig.pose.bones[n] for n in (arm,fore,hand))
        upper=first.rotation_quaternion.copy()
        lower=upper@second.rotation_quaternion
        palm=lower@wrist.rotation_quaternion
        upper=upper@bind_frames[arm].inverted()
        lower=lower@bind_frames[fore].inverted()
        palm=palm@bind_frames[hand].inverted()
        first.rotation_quaternion=upper
        second.rotation_quaternion=upper.inverted()@lower
        wrist.rotation_quaternion=lower.inverted()@palm
        skin_frames=[]
        for start,end,deform in ((arm,fore,upper),(fore,hand,lower)):
            axis=(bind_origins[end][0]-bind_origins[start][0]).normalized()
            swing=axis.rotation_difference(deform@axis)
            twist=swing.inverted()@deform
            angle=2*math.atan2(axis.dot(V((twist.x,twist.y,twist.z))),twist.w)
            helper=rig.pose.bones[start.replace(".","_twist.")]
            relief=.65+(.11*overhead if start==arm else 0.)
            helper.rotation_quaternion=Quaternion(axis,-relief*((angle+PI)%TAU-PI))
            skin_frames.append(deform@helper.rotation_quaternion)
        if hinge:
            # Transport the proximal sleeve's material frame around the flexion
            # axis. The wrist counter-rotates to keep the palm on the crown.
            axis=(bind_origins[hand][0]-bind_origins[fore][0]).normalized()
            before=skin_frames[0]
            aligned=(before@axis).rotation_difference(lower@axis)@before
            lower=lower.slerp(aligned,hinge)
            second.rotation_quaternion=upper.inverted()@lower
            wrist.rotation_quaternion=lower.inverted()@palm
            skin_frames[1]=skin_frames[1].slerp(aligned,hinge)
            rig.pose.bones["forearm_twist."+side].rotation_quaternion=lower.inverted()@skin_frames[1]
        rig.pose.bones["elbow."+side].rotation_quaternion=upper.inverted()@skin_frames[0].slerp(skin_frames[1],.5)


def foot_path(t):
    support=.54
    step=.202
    if t<=support:
        u=t/support
        return -step+2*step*u,0., .28*smooth((u-.70)/.30)-.10*(1-smooth(u/.18))
    u=(t-support)/(1-support)
    pitch=.28*(1-smooth(u/.48))-.10*smooth((u-.62)/.38)
    return (step*cos(PI*u),.119*sin(PI*u)**1.4,pitch)


def road_run_arms(side, sign, swing):
    """Swing a flexed arm from the shoulder, with a small added elbow bend."""
    arm, fore, hand = (part+"."+side for part in ("arm","forearm","hand"))
    upper_bind = origins[fore][0]-origins[arm][0]
    lower_bind = origins[hand][0]-origins[fore][0]
    upper_rest = upper_bind.rotation_difference(V((sign*.48,.10,-.87)).normalized())
    lower_rest = lower_bind.rotation_difference(V((sign*.23,-.94,-.26)).normalized())
    front = .5*(1.-swing)
    across = Quaternion((0,0,1),-sign*.38*front*front)
    shoulder = across @ Quaternion((1,0,0),.03+.76*swing)
    upper = shoulder @ upper_rest
    lower = shoulder @ Quaternion((1,0,0),-.06+.35*swing) @ lower_rest
    rig.pose.bones[arm].rotation_quaternion = upper
    rig.pose.bones[fore].rotation_quaternion = upper.inverted() @ lower
    # The original spread fingers curl across the belly. Keep this small
    # wrist extension fixed in forearm space throughout the running loop.
    fingers = V((-.95*sign,-.27,-.08)).normalized()
    rig.pose.bones[hand].rotation_quaternion = fingers.rotation_difference(
        fingers.lerp(lower_bind.normalized(),.68).normalized())


def road_pose(phase, gif_frame=None):
    """dot-naiwa-0253: a high rear heel, alternating chest-high fists, then a sideways tumble."""
    frame=0. if gif_frame is None else gif_frame
    if frame>=24:
        # Consume key insertion's pending animation update before setting this pose.
        bpy.context.view_layer.update()
    extend=smooth((frame-26)/26)
    settle=smooth((frame-57)/19)
    still=smooth((frame-46)/12)
    wave=TAU*phase
    root=rig.pose.bones["hips"]
    bounce=(-.055+.077*(.5-.5*cos(2*wave-1.6)))*(1-still)
    # Representative GIF landmarks: stumble at 28, low reach at 48,
    # palms down at 54, right side down at 68, belly facing up at 76.
    pitch=.065*smooth((frame-24)/6)+.51*smooth((frame-28)/14)+.96*smooth((frame-40)/13)
    roll=.54*smooth((frame-59)/6)+2.60*smooth((frame-63)/13)+.09*sin((frame-74)*.80)*smooth((frame-72)/2)*(1-smooth((frame-75)/3))
    root.rotation_quaternion=Quaternion((1,0,0),pitch)@Quaternion((0,0,1),roll)
    drift=min(frame,41.)+.5*max(0.,min(25.,frame-41))*(2-min(1.,max(0.,(frame-41)/25)))
    root.location=(.09*sin(PI*min(frame,62)/62)*extend,-.150*drift-.12*settle,bounce)
    shoulder_turn=.145*sin(wave+.22)*(1-still)
    rotate("chest",(1,0,0),.042+.045*cos(2*wave)*(1-still)-.065*settle)
    rig.pose.bones["chest"].rotation_quaternion @= Quaternion((0,0,1),shoulder_turn)
    rotate("head",(1,0,0),-.042-.14*extend+.19*settle)
    for side,s in (("L",1),("R",-1)):
        name=lambda part: part+"."+side
        t=(phase+(0 if s==1 else .5))%1.
        if t<.34:
            u=t/.34
            dy=-.175+.35*u
            dz=0.
            toe=.31*smooth((u-.50)/.50)-.11*(1-smooth(u/.24))
        else:
            u=(t-.34)/.66
            dy=.175*cos(PI*u)+.17*sin(TAU*u)*sin(PI*u)
            dz=.283*sin(PI*u)**1.5
            toe=.31*(1-u)+.93*sin(PI*u)**2-.11*u
        # Toe clearance belongs to the contact phase. Adding it at peak
        # flight forced the ankle against the hip and inverted the bent knee.
        tuck=smooth((dz-.10)/.13)
        clearance=max(.144*sin(toe),-.036*sin(toe))*(1-tuck)
        ankle=origins[name("foot")][0]+V((s*.043*(dz/.283),dy+.105*tuck,dz-.018*tuck-bounce+clearance))
        tucked=V((s*(.225+.057*settle),.16-.37*settle,.205+.08*settle))
        ankle=ankle.lerp(tucked,still)
        leg=ik(name("thigh"),name("shin"),name("foot"),ankle,V((s*.18,-1.,0)))
        rig.pose.bones[name("foot")].rotation_quaternion=leg.inverted()@Quaternion((1,0,0),toe*(1-still)+.38*still)
        swing=cos(TAU*t)
        road_run_arms(side,s,swing)
        if not extend:
            continue
        joints=[rig.pose.bones[name(part)] for part in ("arm","forearm","hand")]
        running=[bone.rotation_quaternion.copy() for bone in joints]
        wrist=V((s*.30,-.441,1.178)).lerp(V((s*.36,-.346,1.074)),settle)
        lower=ik(name("arm"),name("forearm"),name("hand"),wrist,V((s*.94,.65,-.42)))
        fingers=V((-.95*s,-.27,-.08)).normalized()
        aim=V((s*.07,-.62,.60)).lerp(V((s*.47,-.62,-.11)),settle)
        rig.pose.bones[name("hand")].rotation_quaternion=lower.inverted()@fingers.rotation_difference(aim.normalized())
        for bone,start in zip(joints,running):
            bone.rotation_quaternion=start.slerp(bone.rotation_quaternion,extend)
    for shape in list(actor.data.shape_keys.key_blocks)[1:]:
        shape.value=0.
    shapes=actor.data.shape_keys.key_blocks
    shapes["TailTuck"].value=settle
    if run_joint_keys[-1] in shapes:
        step=(phase%1.)*len(run_joint_keys)
        index=int(step)
        shapes[run_joint_keys[index]].value=(1-extend)*(1-(step-index))
        shapes[run_joint_keys[(index+1)%len(run_joint_keys)]].value=(1-extend)*(step-index)
    solve_open_arm_bind()
    if frame>=24:
        # The support changes from feet to fingertips to the side/back. Bake
        # contact from the actual deforming mesh so no plane or physics runtime is needed.
        import numpy as np
        bpy.context.view_layer.update()
        mesh=actor.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        xyz=np.empty((len(mesh.vertices),3),dtype=np.float32)
        mesh.vertices.foreach_get("co",xyz.ravel())
        contact=.007-float(xyz[:,2].min())
        root.location.z+=contact if contact>0 else contact*smooth((frame-39)/5)


# Source-video seconds, torso pitch, head pitch, pelvis height change,
# open mouth, narrowing lids, hand lift and weight transferred onto the back.
# One uninterrupted take: throw back, fold, clutch the crown, fold again, topple.
LAUGH_BEATS = (
    (1.55, 0.,   0.,    0.,   0.,  0., 0.,  0.),
    (1.83, .28, .15,  -.090, .38, .86, 0.,  0.),
    (2.12,-.47,-.36,  -.015,1.00, .85, .09, 0.),
    (3.50,-.47,-.34,  -.020, .96, .82, .09, 0.),
    (3.86,-.20,-.16,  -.024,1.00, .87, .32, 0.),
    (4.39, .71, .21,  -.132, .83,1.00, 0.,  0.),
    (4.61, .65, .18,  -.122, .50, .98, 0.,  0.),
    (4.98, .00,-.04,  -.025,1.00, .00, .06, 0.),
    (5.52,-.12,-.09,  -.035, .87, .95, .11, 0.),
    (6.48,-.20,-.14,  -.023, .99, .95, .10, 0.),
    (6.82, .44, .04,  -.104, .90,1.00, .56, 0.),
    (7.12, .35, .12,  -.093, .77,1.00,1.00, 0.),
    (7.44, .04,-.10,  -.036, .96, .91,1.00, 0.),
    (8.05, .04,-.08,  -.035, .95, .93,1.00, 0.),
    (8.53, .00,-.06,  -.029, .92, .90, .44, 0.),
    (8.82, .04,-.04,  -.036, .84, .96, 0.,  0.),
    (9.28,-.04,-.16,  -.020,1.00, .00, 0.,  0.),
    (9.64, .70, .18,  -.136, .85,1.00, 0.,  0.),
    (10.07,.72, .15,  -.140, .94,1.00, 0.,  0.),
    (10.29,.47, .18,  -.104, .49, .99, 0.,  0.),
    (10.74,-.46,-.32, -.018,1.00, .84, .05, 0.),
    (11.95,-.49,-.35, -.019, .98, .88, .05, 0.),
    (12.32,-.27,-.14, -.015, .20, .00, .03, 0.),
    (12.64,-.21,-.10, -.015, .16, .00, .03, 0.),
    (13.08, .73, .19, -.155, .88,1.00, 0.,  0.),
    (13.34, .04,-.12, -.010, .90, .45, .15, .13),
    (13.53,-.12,-.08,  .000, .95, .16, .32, .55),
    (13.78, .12, .02,  .000, .88, .08, .24,1.00),
    (13.96, .08, .00,  .000, .92, .03, .08, .90),
    (14.19, .09, .02,  .000, .94, .00, .05, .96),
    (14.53, .09, .02,  .000, .85, .00, .05, .96),
    # The source cuts to idle. Roll to a crouch before returning control.
    (14.98, .51, .20, -.090, .39, .75, .16, .44),
    (15.26, .49, .10, -.145, .15, .55, .08, .06),
    (15.55, .00, .00,  .000, .00, .00, .00, .00),
)


def laugh_beat(t):
    for start,end in zip(LAUGH_BEATS,LAUGH_BEATS[1:]):
        if t <= end[0]:
            w = smooth((t-start[0])/(end[0]-start[0]))
            return [a+(b-a)*w for a,b in zip(start[1:],end[1:])]
    return LAUGH_BEATS[-1][1:]


def palm_fist_pose(frame):
    """Hop to the reference's wide stance, display the hands, then recover."""
    t=frame
    if t<=0 or t>=CLIPS["palm_fist"]:
        return
    turn=smooth((t-5)/9)
    hands=smooth((t-3)/14)
    settled=smooth((t-8)/9)
    jump=.115*sin(PI*max(0.,min(1.,(t-5)/9)))
    dip=.050*smooth(t/4)*(1-smooth((t-4)/4))
    landing=.022*smooth((t-12)/3)*(1-smooth((t-15)/3))
    hold=max(0.,min(1.,(frame-18)/(CLIPS["palm_fist"]-36)))
    sway=sin(TAU*hold)*sin(PI*hold)**2
    recovery=frame-(CLIPS["palm_fist"]-18)
    shift=.031*sway
    if recovery>0:
        # Transfer weight onto the opposite foot during each small inward step.
        turn=1-smooth(recovery/17)
        hands=1-smooth((recovery-1)/16)
        settled=1-smooth((recovery-1)/16)
        first=smooth(recovery/8)
        second=smooth((recovery-8)/9)
        shift=-.042*sin(PI*first)**2+.034*sin(PI*second)**2
    root=rig.pose.bones["hips"]
    root.location=(shift,0,jump-dip-.155*settled-landing)
    rotate("hips",(0,0,1),.57*turn)
    rotate("chest",(0,0,1),.10*turn)
    rig.pose.bones["chest"].rotation_quaternion @= Quaternion((0,1,0),.018*sway)
    rotate("head",(0,0,1),.12*turn)
    blocks=actor.data.shape_keys.key_blocks
    blocks["PalmFist"].value=hands
    for side,s in (("L",1),("R",-1)):
        thigh,shin,foot,arm,fore,hand=(part+"."+side for part in ("thigh","shin","foot","arm","forearm","hand"))
        if recovery>0:
            # Interpolate each planted sole in world space while the hips
            # rotate independently. Only the moving foot leaves the ground.
            step=first if side=="L" else second
            rest=origins[foot][0]
            wide=hips+Quaternion((0,0,1),.57)@(rest-hips+V((s*.181,-s*.048,0)))
            world=wide.lerp(rest,step)
            world.z+=.040*sin(PI*step)
            ankle=hips+root.rotation_quaternion.inverted()@(world-hips-root.location)
            yaw=(.57+s*.55)*(1-step)-.57*turn
        else:
            ankle=origins[foot][0]+V((s*.181*turn,-s*.048*turn,jump-root.location.z))
            ankle-=root.rotation_quaternion.inverted()@V((root.location.x,0,0))
            yaw=s*.55*turn
        leg=ik(thigh,shin,foot,ankle,V((s*(.13+1.24*turn),-1+.21*turn,0)))
        rig.pose.bones[foot].rotation_quaternion=leg.inverted()@Quaternion((0,0,1),yaw)
        if not hands:
            continue
        joints=[rig.pose.bones[b] for b in (arm,fore,hand)]
        rest=[b.rotation_quaternion.copy() for b in joints]
        if side=="L":
            target,pole=V((.60,-.313,1.241)),V((.38,.23,-.84))
            # World-space finger direction and thumb edge match the open
            # palm in the frontal source. Compensate for the torso's turn.
            fingers=V((.68,-.10,.73)).normalized()
            thumb=V((-.81,-.28,.50))
            thumb=(thumb-fingers*thumb.dot(fingers)).normalized()
            grip=Quaternion((0,0,1),-.67)@Matrix((-fingers,fingers.cross(thumb),thumb)).transposed().to_quaternion()
        else:
            target,pole=V((-.222,-.354,.951)),V((-.94,.42,-.32))
            grip=Quaternion((0,1,0),-.26)@Quaternion((1,0,0),-.26)
        lower=ik(arm,fore,hand,target,pole)
        shoulder=joints[0].rotation_quaternion.copy()
        if side=="L":
            # Spread the change of palm orientation along the raised arm;
            # keep wrist and elbow on the same bend plane.
            upper_dir=(origins[fore][0]-origins[arm][0]).normalized()
            lower_dir=(origins[hand][0]-origins[fore][0]).normalized()
            normal=upper_dir.cross(lower_dir).normalized()
            bent=(shoulder@upper_dir).cross(lower@lower_dir).normalized()
            shoulder=shoulder.slerp((shoulder@normal).rotation_difference(bent)@shoulder,.60)
            lower=(lower@normal).rotation_difference(bent)@lower
            palm=lower.inverted()@grip
            roll=2*math.atan2(lower_dir.dot(V((palm.x,palm.y,palm.z))),palm.w)
            lower=lower@Quaternion(lower_dir,.5*((roll+PI)%TAU-PI))
        for joint,start,end in zip(joints,rest,(shoulder,shoulder.inverted()@lower,lower.inverted()@grip)):
            joint.rotation_quaternion=start.slerp(end,hands)


def pose(name,u,opening=True,convert_arms=True):
    blocks=actor.data.shape_keys.key_blocks
    for side in ("L","R"):
        rig.pose.bones["arm."+side].location=(0,0,0)
    for key in ("PalmElbow","PalmRadiusHold","WalkHipL","WalkHipR","LaughAxilla"):
        if key in blocks:
            blocks[key].value=0.
    for key,amount in zip(laugh_arm_keys,playback_sleeve_weights(u*CLIPS["laugh"]) if name=="laugh" else (0.,)*3):
        if key in blocks:
            blocks[key].value=amount
    if "PalmFist" in blocks:
        blocks["PalmFist"].value=0.
    if name=="palm_fist":
        pose("idle",0,convert_arms=False)
        palm_fist_pose(u*CLIPS[name])
        if "PalmElbow" in blocks:
            blocks["PalmElbow"].value=smooth((blocks["PalmFist"].value-.32)/.58)
        if "PalmRadiusHold" in blocks:
            blocks["PalmRadiusHold"].value=blocks["PalmElbow"].value
        solve_open_arm_bind()
        return
    if name=="run":
        road_pose(u)
        return
    if name=="stumble":
        road_pose(u*CLIPS["stumble"]/CLIPS["run"],80*u)
        return
    rig.pose.bones["hips"].rotation_quaternion=Quaternion()
    p=TAU*u
    moving=name=="walk"
    laugh,smile_eyes,stifle=0.,0.,0.
    blink=max(0.,1-abs(u-.62)/.043) if name=="idle" else 0.
    bounce=.004*(1-cos(p))
    lean=sway=lift=reach=0.
    if moving:
        bounce=-.067+.039*(.5-.5*cos(2*p-.4))
        lean=.175
        sway=sin(p)*.039
    if name=="laugh":
        t_ref=1.55+u*CLIPS["laugh"]/FPS
        lean,head_pitch,bounce,laugh,smile_eyes,lift,fallen=laugh_beat(t_ref)
        if opening and 6.48<t_ref<8.82:
            # One continuous upstroke and downstroke, through the chest-height pose.
            if t_ref<7.12:
                lift=.10+.90*smooth((t_ref-6.48)/.64)
            elif t_ref>8.05:
                lift=1-smooth((t_ref-8.05)/.77)
            reach=smooth((lift-.10)/.30)
        if t_ref>13.17:
            bpy.context.view_layer.update()
        pulse=(sin(13*t_ref)+.34*sin(21*t_ref))*.012*laugh*(1-fallen)
        lean+=pulse
        head_pitch-=.51*max(0.,lean)
        bounce-=.35*abs(pulse)
        sway=.039*sin(3.1*t_ref)*laugh*(1-fallen)
    elif name=="stifle":
        stifle=smooth(u/.14)*smooth((1-u)/.17)
        bounce=0.
    root=rig.pose.bones["hips"]
    root.location=(0,0,bounce)
    if name=="laugh":
        # Move the pelvis back as the belly and knees come forward. During
        # the original stationary fall both bent legs leave the ground.
        hip_pitch=.28*lean
        root.rotation_quaternion=(Quaternion((0,0,1),-.47*fallen)
            @ Quaternion((1,0,0),hip_pitch-1.68*fallen)
            @ Quaternion((0,0,1),.52*fallen))
        root.location.x=.09*fallen
        root.location.y=.10*max(0.,lean)+.32*fallen
        lean-=hip_pitch
    rotate("chest",(1,0,0),lean)
    rig.pose.bones["chest"].rotation_quaternion @= Quaternion((0,0,1),sway)
    rotate("head",(1,0,0),head_pitch if name=="laugh" else -.28*lean-.23*laugh)
    shrug=.035*smooth((lift-.38)/.60)
    for side,s in (("L",1),("R",-1)):
        n=lambda part: part+"."+side
        t=(u+(0 if s==1 else .5))%1.
        dy,dz,pitch=foot_path(t) if moving else (0.,0.,0.)
        if moving and "WalkHip"+side in blocks:
            blocks["WalkHip"+side].value=smooth(dz/.106)
        foot=origins[n("foot")][0].copy()+V((0,dy,dz-bounce))
        if name=="laugh":
            # World-space planted ankles until the feet curl up in the fall.
            pelvis_rot=Quaternion((1,0,0),hip_pitch)
            planted=hips+pelvis_rot.inverted()@(foot-hips-V((0,.10*max(0.,lean+hip_pitch),0)))
            curled=V((s*(.235 if s==1 else .25),-.155 if s==1 else .012,.27 if s==1 else .16))
            foot=planted.lerp(curled,fallen)
            pitch=-.36*fallen
        # Pivot near the toe at push-off so the toes stay above the ground.
        pitch=-pitch
        foot.z+=max(0.,.145*sin(-pitch)) if pitch<0 else .037*sin(pitch)
        q=ik(n("thigh"),n("shin"),n("foot"),foot,V((s*.13,-1,0)))
        rig.pose.bones[n("foot")].rotation_quaternion=q.inverted()@Quaternion((1,0,0),-pitch)
        if name=="laugh":
            rig.pose.bones[n("foot")].rotation_quaternion=q.inverted()@Quaternion((1,0,0),-hip_pitch+pitch)
        grip_adjust=Quaternion()
        target=origins[n("hand")][0].copy()
        pole=V((s,-.1,-.35))
        if moving:
            swing=cos(TAU*t)
            target=V((s*(.435+.014*swing),-.087+.139*swing,.795-.021*swing))
            pole=V((s*.15,.94,-.47))
        else:
            inset=.013
            target+=V((s*(-inset-.012*laugh),-.008-.013*laugh,.020*laugh))
            if name in ("idle","stifle"):
                target.y+=.017
            if name=="laugh":
                # The belly follows the pelvis. Keep the planted palms there
                # when the upper torso bows or leans back.
                chest_rotation=rig.pose.bones["chest"].rotation_quaternion
                target.y-=.009*laugh
                target=chest+chest_rotation.inverted()@(target-chest)
                # Arc around the belly and face, then let the spread fingers
                # wrap onto the crown while it nods under the two hands.
                crown=neck+Quaternion((1,0,0),head_pitch)@(V((s*.254,-.090,1.476))-neck)
                target=target.lerp(crown,lift)
                target.y-=.15*sin(PI*lift)
                target.x+=s*(.056+.066*reach)*sin(PI*lift)
                # Extend the two-link reach only while the hands frame the crown.
                opening_weight=smooth((u*CLIPS["laugh"]-124)/8)*smooth((166-u*CLIPS["laugh"])/6) if open_laugh_elbows else 0.
                if opening_weight:
                    a,b,c=(origins[n(k)][0] for k in ("arm","forearm","hand"))
                    root=a+V((0,0,shrug))
                    ray=target-root
                    ab,bc=(b-a).length,(c-b).length
                    angle=math.acos(max(-1.,min(1.,(ab*ab+bc*bc-ray.length_squared)/(2*ab*bc))))
                    distance=math.sqrt(ab*ab+bc*bc-2*ab*bc*cos(min(PI-.002,angle+math.radians(18)*opening_weight)))
                    crown_grip=(Quaternion((1,0,0),head_pitch) @ Quaternion((0,1,0),s*.36)
                                @ Quaternion((1,0,0),-1.44))
                    resting_grip=chest_rotation.inverted().slerp(crown_grip,lift)
                    finger=resting_grip@V((-.147*s,-.035,.003))
                    tip=target+finger
                    axis=(tip-root).normalized()
                    span=(tip-root).length
                    along=(distance**2+span**2-finger.length_squared)/(2*span)
                    radial=(ray-axis*ray.dot(axis)).normalized()
                    target=root+along*axis+math.sqrt(max(0.,distance**2-along**2))*radial
                    direction=ray.normalized().lerp((target-root).normalized(),.42).normalized()
                    target=root+distance*direction
                    grip_adjust=finger.rotation_difference(tip-target)
            pole=V((s,.57,-.36))
            if name=="laugh":
                pole=pole.lerp(V((s*.95,-.11,-.73)),lift)
        lower_arm=ik(n("arm"),n("forearm"),n("hand"),target,pole,shrug)
        wrist=rig.pose.bones[n("hand")]
        # Counter the elbow rotation so the inner palm follows the belly.
        wrist.rotation_quaternion=lower_arm.inverted()@Quaternion((0,0,1),s*.23)
        if name=="laugh":
            # Rotate the palm normal from the belly onto the scalp. This
            # keeps the thumbs along the crown instead of pointing skyward.
            crown_grip=(Quaternion((1,0,0),head_pitch) @ Quaternion((0,1,0),s*.36)
                        @ Quaternion((1,0,0),-1.44))
            grip=grip_adjust@chest_rotation.inverted().slerp(crown_grip,lift)
            if reach:
                # Preserve the elbow's bend plane. Independent shortest rotations
                # along the two bones twist the soft forearm at overhead reach.
                arm,fore=rig.pose.bones[n("arm")],rig.pose.bones[n("forearm")]
                upper=(origins[n("forearm")][0]-origins[n("arm")][0]).normalized()
                lower=(origins[n("hand")][0]-origins[n("forearm")][0]).normalized()
                bind_normal=upper.cross(lower).normalized()
                shoulder=arm.rotation_quaternion.copy()
                bend_normal=(shoulder@upper).cross(lower_arm@lower).normalized()
                upper_frame=(shoulder@bind_normal).rotation_difference(bend_normal)@shoulder
                lower_frame=(lower_arm@bind_normal).rotation_difference(bend_normal)@lower_arm
                # Share palm rotation with the forearm while keeping the wrist
                # position and the direction of both fingers and palm on the crown.
                palm=lower_frame.inverted()@grip
                roll=2*math.atan2(lower.dot(V((palm.x,palm.y,palm.z))),palm.w)
                roll=(roll+PI)%TAU-PI
                lower_frame=lower_frame@Quaternion(lower,.48*roll)
                # The shoulder is sewn into the chest: share axial roll with
                # the elbow instead of winding up the entire armpit.
                arm.rotation_quaternion=shoulder.slerp(upper_frame,(.60-.14*shrug/.035)*reach)
                lower_arm=lower_arm.slerp(lower_frame,reach)
                fore.rotation_quaternion=arm.rotation_quaternion.inverted()@lower_arm
            wrist.rotation_quaternion=Quaternion().slerp(lower_arm.inverted()@grip,smooth(laugh/.45))
        if name=="walk":
            # The bind pose points the fingers at the belly. Turn them down and
            # forward when swinging the arm so they clear the widest rib section.
            finger=V((-.95*s,-.27,-.08)).normalized()
            aim=V((s*.12,-.69+.38*swing,-.76-.28*swing)).normalized()
            wrist.rotation_quaternion=lower_arm.inverted()@finger.rotation_difference(aim)
    if run_joint_keys[-1] in blocks:
        for key in run_joint_keys:
            blocks[key].value=0.
    for key,val in (("Laugh",laugh),("LaughSquint",smile_eyes),("Stifle",stifle),("Blink",blink),("TailTuck",fallen if name=="laugh" else 0.),("BlushEase",4*stifle*(1-stifle))):
        actor.data.shape_keys.key_blocks[key].value=val
    relief=smooth((lift-.88)/.115)
    axilla=blocks.get("LaughAxilla")
    if axilla:
        axilla.value=relief
    if convert_arms:
        hinge=sum(laugh_arm_weights(u*CLIPS["laugh"])) if open_laugh_elbows and name=="laugh" else 0.
        solve_open_arm_bind(relief,hinge)
    if name=="laugh" and t_ref>13.17:
        # Plant the actual folded mesh. A short upward hop precedes back contact.
        bpy.context.view_layer.update()
        skin=actor.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        co=np.empty((len(skin.vertices),3),np.float32)
        skin.vertices.foreach_get("co",co.ravel())
        floor_mix=smooth((t_ref-13.17)/.16)*(1-smooth((t_ref-15.25)/.30))
        air=sin(PI*min(1.,max(0.,(t_ref-13.31)/.46)))**2
        root.location.z+=floor_mix*(.006+.135*air-float(co[:,2].min()))


def stash(owner,name,action):
    anim=owner.animation_data
    slot=anim.action_slot
    anim.action=None
    track=anim.nla_tracks.new()
    track.name=name
    strip=track.strips.new(name,1,action)
    strip.action_slot=slot
    track.mute=True


def fair_limb(shape,posed,rotations,rows,first,last):
    """Continue each skin strip's tangent across a flexed elbow or knee."""
    field=posed[np.asarray(rows)]
    start,end=field[first],field[last]
    chord=np.linalg.norm(end-start,axis=1,keepdims=True)
    lead=(start-field[first-1])*(last-first)/3
    trail=(field[last+1]-end)*(last-first)/3
    lead*=np.minimum(1.,.52*chord/np.maximum(np.linalg.norm(lead,axis=1,keepdims=True),1.e-6))
    trail*=np.minimum(1.,.52*chord/np.maximum(np.linalg.norm(trail,axis=1,keepdims=True),1.e-6))
    for i in range(first+1,last):
        t=(i-first)/(last-first)
        fair=(1-t)**3*start+3*t*(1-t)**2*(start+lead)+3*t*t*(1-t)*(end-trail)+t**3*end
        for v,d in zip(rows[i],fair-field[i]):
            skin_matrix=sum(w*rotations[n] for n,w in weights[v].items())
            shape[v]+=np.linalg.solve(skin_matrix,d)


def fair_roots(shape, posed, rotations):
    # A strip joining a wide torso to a moving limb must keep a continuous
    # tangent at the limb even when neighbouring skin matrices differ.
    for hip,rows in joint_strips:
        if not hip:
            continue
        field=posed[np.asarray(rows)].copy()
        for i,row in enumerate(rows):
            for j,v in enumerate(row):
                matrix=sum(w*rotations[n] for n,w in weights[v].items())
                field[i,j]+=matrix@(shape[v]-states["Basis"][v])
        start,end=field[0],field[-2]
        chord=np.linalg.norm(end-start,axis=1,keepdims=True)
        tangent=end-field[-1]
        control=end+tangent/np.maximum(1e-7,np.linalg.norm(tangent,axis=1,keepdims=True))*.38*chord
        rest=base[np.asarray(rows[:-1])]
        dist=np.linalg.norm(np.diff(rest,axis=0),axis=2).cumsum(axis=0)
        if hip:
            fair_leg=field.copy()
            # Fair the whole leg once, including both ends of the old knee
            # correction. Fixed end rings keep the foot planted at any bend.
            for _ in range(35):
                fair_leg[1:-1]=.48*fair_leg[1:-1]+.26*(fair_leg[:-2]+fair_leg[2:])
            spectrum=np.fft.rfft(fair_leg,axis=1)
            spectrum[:,4:]=0
            fair_leg=np.fft.irfft(spectrum,n=field.shape[1],axis=1)
        for i,row in enumerate(rows[1:-2],1):
            t=(dist[i-1]/np.maximum(dist[-1],1e-8))[:,None]
            fair=(1-t)**2*start+2*t*(1-t)*control+t*t*end
            if hip:
                blend=smooth(i/3)*smooth((len(rows)-2-i)/3)
                fair=field[i]+blend*(fair_leg[i]-field[i])
            for v,d in zip(row,fair-field[i]):
                matrix=sum(w*rotations[n] for n,w in weights[v].items())
                shape[v]+=np.linalg.solve(matrix,d)

def local_skin_state():
    bpy.context.view_layer.update()
    posed=np.empty_like(base,dtype=np.float32)
    actor.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices.foreach_get("co",posed.ravel())
    rotations={n:np.asarray((rig.pose.bones[n].matrix@rig.data.bones[n].matrix_local.inverted()).to_3x3())
               for n in bind_origins}
    return posed,rotations


def transfer_correction(shape, delta, rotations, active):
    for index in active:
        matrix=sum(w*rotations[n] for n,w in weights[index].items())
        shape[index]+=np.linalg.solve(matrix,delta[index])


def laugh_arm_weights(frame):
    up=1-smooth((frame-132)/10)
    down=smooth((frame-153)/7)
    envelope=smooth((frame-124)/4)*smooth((166-frame)/4)
    return tuple(envelope*w for w in (up,1-up-down,down))


def playback_sleeve_weights(frame):
    if not timed_sleeve:
        return laugh_arm_weights(frame)
    # At these transition poses the inner surface needs the preceding round
    # section a little longer. Key the blend without changing the IK timing.
    if 124<=frame<=132:
        gain=np.interp(frame,(124,126,128,130,132),(0.,.44,.72,.74,1.))
        return gain,0.,0.
    if 153<=frame<=160:
        hold=(1.,.9,.8,.63,.585,.36,.18,0.)
        lower=(0.,.1,.2,.27,.315,.44,.72,1.)
        t=np.arange(153,161)
        return 0.,np.interp(frame,t,hold),np.interp(frame,t,lower)
    return laugh_arm_weights(frame)


def round_flexed_sleeve(posed, rest, rows):
    """Sweep stable round sections along a broad tangent-continuous elbow."""
    field=posed[rows].astype(float)
    guide=field.copy()
    # Work in the original material strips. Fix both ends so the smooth arc
    # meets the unchanged upper arm and wrist with their original tangents.
    for _ in range(36):
        inner=guide[3:18]
        guide[3:18]=.42*inner+.25*(guide[2:17]+guide[4:19])+.04*(np.roll(inner,1,axis=1)+np.roll(inner,-1,axis=1))
    center=guide.mean(axis=1,keepdims=True)
    radial=guide-center
    old_width=np.mean(np.linalg.norm(field-field.mean(axis=1,keepdims=True),axis=2),axis=1)
    width=np.mean(np.linalg.norm(radial,axis=2),axis=1)
    for j in range(3,18):
        mix=smooth((j-2)/4)*smooth((18-j)/4)
        guide[j]=field[j]+mix*(guide[j]+radial[j]*min(.18,max(0.,old_width[j]/width[j]-1))-field[j])
    return guide


def limit_sleeve_folds(deltas, neutral, original_bind, sleeve_mask):
    """Keep the new rounded sections from crossing during their blends."""
    if protected:
        doc,binary=split_glb(protected)
        part=doc["meshes"][0]["primitives"][0]
        position=accessor(doc,binary,part["attributes"]["POSITION"])
        lookup=KDTree(len(original_bind))
        for i,p in enumerate(neutral if "LaughArmSmooth" in doc["meshes"][0]["extras"]["targetNames"] else original_bind):
            lookup.insert(p,i)
        lookup.balance()
        ids=np.array([lookup.find((x,-z,y))[1] for x,y,z in position])
        triangles=ids[accessor(doc,binary,part["indices"]).reshape(-1,3)]
    else:
        mesh.calc_loop_triangles()
        triangles=np.array([tuple(t.vertices) for t in mesh.loop_triangles])
    upper=np.array([sum(w for n,w in bind.items() if n.split(".")[0] in ("arm","forearm","arm_twist","forearm_twist")) for bind in weights])
    local=triangles[(sleeve_mask[triangles]>0).any(axis=1)&(upper[triangles]>.885).all(axis=1)]
    active=np.unique(local)
    local=np.searchsorted(active,local)
    edges=np.sort(np.vstack([local[:,[0,1]],local[:,[1,2]],local[:,[2,0]]]),axis=1)
    codes=edges[:,0].astype(np.int64)*len(active)+edges[:,1]
    order=codes.argsort()
    paired=np.flatnonzero(np.diff(codes[order])==0)
    edge_faces=np.tile(np.arange(len(local)),3)[order]
    left,right=edge_faces[paired],edge_faces[paired+1]

    def dot_normals(points):
        a,b,c=points[local].transpose(1,0,2)
        n=np.cross(b-a,c-a)
        area=np.linalg.norm(n,axis=1)
        n/=np.maximum(area[:,None],1.e-10)
        dots=(n[left]*n[right]).sum(axis=1)
        return np.where((area[left]<1.e-9)|(area[right]<1.e-9),1.,dots)

    bind_ok=dot_normals(neutral[active])>.85
    names=list(bind_origins)
    bind=np.array([[weights[i].get(n,0) for n in names] for i in active])
    samples=[]
    for frame in range(124,167):
        pose("laugh",frame/CLIPS["laugh"])
        points,rotations=local_skin_state()
        skin=(bind@np.array([rotations[n].ravel() for n in names])).reshape(-1,3,3)
        offset=np.einsum("k,kvc->vc",laugh_arm_weights(frame),deltas[:,active])
        offset=np.einsum("vij,vj->vi",skin,offset)
        points=points[active]
        before=dot_normals(points)
        threshold=np.where(before>.02,np.minimum(.18,before),np.minimum(-.02,before))
        samples.append((points,offset,threshold))
    attenuate=np.ones(len(active))
    neighbors={}
    for i,j in np.unique(edges,axis=0):
        neighbors.setdefault(i,set()).add(j)
        neighbors.setdefault(j,set()).add(i)
    for _ in range(32):
        bad=np.zeros(len(left),bool)
        for points,offset,threshold in samples:
            bad|=bind_ok&(dot_normals(points+attenuate[:,None]*offset)<threshold)
        if not bad.any():
            break
        region=set(local[np.r_[left[bad],right[bad]]].ravel())
        visited=set()
        for amount in (.45,.74,.91):
            if not region:
                break
            attenuate[list(region)]*=amount
            visited.update(region)
            region=set().union(*(neighbors[i] for i in region))-visited
    deltas[:,active]*=attenuate[None,:,None]
    return deltas


def fair_inner_elbow(guide, posed, mask, side, strength=1.):
    arm,elbow,wrist=(np.asarray(rig.pose.bones[n+"."+side].head) for n in ("arm","forearm","hand"))
    handward=wrist-elbow
    bodyward=arm-elbow
    inward=handward/np.linalg.norm(handward)+bodyward/np.linalg.norm(bodyward)
    inward/=max(1e-7,np.linalg.norm(inward))
    rows=np.array(upper_arm_rings[0 if side=="L" else 1])
    field=posed[rows]
    offset=field-field.mean(axis=1,keepdims=True)
    inside=np.clip((offset@inward+.013)/.080,0.,1.)
    for j in range(3,18):
        mask[rows[j]]=np.maximum(mask[rows[j]],strength*.9*inside[j]*smooth((j-2)/4)*smooth((18-j)/5))
    # Fair the compressed longitudinal strips with fixed end rings.
    a,b=field[3],field[16]
    lead=a+2*(a-field[2])
    trail=b+2*(b-field[17])
    for i in range(4,16):
        t=(i-3)/13
        fair=(1-t)**3*a+3*t*(1-t)**2*lead+3*t*t*(1-t)*trail+t**3*b
        guide[rows[i]]+=mask[rows[i],None]*(fair-field[i])


hand_coords=np.asarray(states["Basis"])+(np.asarray(palm_fist_shape)-base)
actor.shape_key_add(name="PalmFist").data.foreach_set("co",hand_coords.astype(np.float32).ravel())

# Fair the underside of the shoulder bridge in the full head-touch pose.
# The torso boundary and the outer sleeve stay pinned. Bake back through
# the same four-weight skin instead of moving the chest or changing the bind.
pose("laugh",142/CLIPS["laugh"])
evaluated,skin_rotations=local_skin_state()
axilla_shape=np.asarray(states["Basis"]).copy()
axilla_mask=np.array([
    .90*smooth((abs(a)-.202)/.073)*smooth((.500-abs(a))/.105)
    *smooth((b+.242)/.070)*smooth((.144-b)/.077)
    *smooth((c-.929)/.094)*smooth((1.294-c)/.081)
    for a,b,c in base])
# Give the seam and its first sleeve rings room to converge together.
guide=evaluated.copy()
for side in ("L","R"):
    fair_inner_elbow(guide,evaluated,axilla_mask,side,.72)
for hip,rows in joint_strips:
    if hip:
        continue
    section=np.asarray(rows[:10])
    posed=evaluated[section]
    root=posed[0]
    end=posed[-2]
    radius=np.linalg.norm(end-root,axis=1,keepdims=True)
    origin_ids=section[0]
    # The boundary of the opening follows the chest. Take its tangent
    # from the adjacent torso surface instead of the already folded sleeve.
    outward=np.zeros_like(root)
    torso_neighbors={int(i):set() for i in origin_ids}
    for poly in faces:
        if min(poly)>=108*160 or max(poly)>=108*160:
            continue
        if not set(poly).intersection(torso_neighbors):
            continue
        for i in poly:
            if i in torso_neighbors:
                torso_neighbors[i].update(set(poly)-torso_neighbors.keys())
    for a,i in enumerate(origin_ids):
        candidates=sorted(k for k in torso_neighbors[i] if np.linalg.norm(base[k]-base[i])<.035)
        if candidates:
            tangent=root[a]-evaluated[candidates].mean(axis=0)
            outward[a]=tangent/max(np.linalg.norm(tangent),1e-5)
    following=posed[-1]-end
    following/=np.maximum(np.linalg.norm(following,axis=1,keepdims=True),1e-7)
    lead=root+.26*radius*outward
    trail=end-.32*radius*following
    length=np.linalg.norm(np.diff(base[section[:-1]],axis=0),axis=2).cumsum(axis=0)
    for i,row in enumerate(section[1:-2],1):
        t=(length[i-1]/np.maximum(length[-1],1e-7))[:,None]
        fair=(1-t)**3*root+3*t*(1-t)**2*lead+3*t*t*(1-t)*trail+t**3*end
        blend=axilla_mask[row,None]
        guide[row]+=blend*(fair-posed[i])
active=np.flatnonzero(axilla_mask)
for i in active:
    x,y,z=evaluated[i]
    bridge=math.exp(-((abs(x)-.309)/.052)**2-((y+.067)/.067)**2-((z-1.117)/.056)**2)
    guide[i]+=np.array((math.copysign(.020,x),-.010,0.))*bridge*axilla_mask[i]
guide+=relax_shoulders(guide,axilla_mask,34,(.48,))
delta=guide+relax_shoulders(guide,axilla_mask,56,(.50,-.53))-evaluated
deformation=np.zeros_like(evaluated)
transfer_correction(deformation,delta,skin_rotations,active)

# Limit the correction at any edge that would turn in on itself. Evaluate
# the skinning across the rising arm, the hold, and the return.
mesh.calc_loop_triangles()
triangles=np.array([tuple(t.vertices) for t in mesh.loop_triangles])
local=triangles[np.flatnonzero((axilla_mask[triangles]>0).any(axis=1))]
edges=np.sort(np.vstack([local[:,[0,1]],local[:,[1,2]],local[:,[2,0]]]),axis=1)
code=edges[:,0].astype(np.int64)*len(base)+edges[:,1]
order=code.argsort()
paired=np.flatnonzero(np.diff(code[order])==0)
edge_faces=np.tile(np.arange(len(local)),3)[order]
left,right=edge_faces[paired],edge_faces[paired+1]
samples=[]
used=np.unique(local)
mask=np.isin(used,active)
local_ids=np.searchsorted(used,local)
bone_names=list(bind_origins)
skin_weights=np.array([[weights[index].get(name,0.) for name in bone_names] for index in used[mask]])
for frame in range(124,166):
    pose("laugh",frame/CLIPS["laugh"])
    bpy.context.view_layer.update()
    actor.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices.foreach_get("co",evaluated.ravel())
    mats=np.array([np.asarray((rig.pose.bones[name].matrix@rig.data.bones[name].matrix_local.inverted()).to_3x3())
                   for name in bone_names])
    skin_mats=np.zeros((len(used),3,3),dtype=np.float32)
    skin_mats[mask]=(skin_weights@mats.reshape(-1,9)).reshape(-1,3,3)
    lift=laugh_beat(1.55+frame/FPS)[5]
    t_ref=1.55+frame/FPS
    if 6.48<t_ref<7.12:
        lift=.10+.90*smooth((t_ref-6.48)/.64)
    elif 8.05<t_ref<8.82:
        lift=1-smooth((t_ref-8.05)/.77)
    samples.append((evaluated[used].copy(),skin_mats*smooth((lift-.88)/.115)))

def angles(points):
    a,b,c=points[local_ids].transpose(1,0,2)
    normals=np.cross(b-a,c-a)
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-10)
    return (normals[left]*normals[right]).sum(axis=1)

stable=[angles(points)>.25 for points,_ in samples]
neighbors={}
for first,second in np.unique(edges,axis=0):
    neighbors.setdefault(first,set()).add(second)
    neighbors.setdefault(second,set()).add(first)
for _ in range(12):
    failed=np.zeros(len(left),bool)
    for (points,matrices),allowed in zip(samples,stable):
        offset=np.einsum("ijk,ik->ij",matrices,deformation[used])
        failed|=allowed&(angles(points+offset)<.04)
    if not failed.any():
        break
    affected=set(local[np.r_[left[failed],right[failed]]].ravel())
    visited=set()
    for fraction in (.59,.78,.91):
        if not affected:
            break
        deformation[list(affected)]*=fraction
        visited.update(affected)
        affected=set().union(*(neighbors[i] for i in affected))-visited
axilla_shape+=deformation
actor.shape_key_add(name="LaughAxilla").data.foreach_set("co",axilla_shape.astype(np.float32).ravel())

pose("palm_fist",22/CLIPS["palm_fist"])
posed,rotations=local_skin_state()
palm_mask=np.array([
    .64*smooth((x-.218)/.059)*smooth((.48-x)/.091)
    *smooth((y+.250)/.070)*smooth((.13-y)/.075)
    *smooth((z-.945)/.105)*smooth((1.28-z)/.085)
    for x,y,z in base])
guide=posed.copy()
fair_inner_elbow(guide,posed,palm_mask,"L")
delta=guide+relax_shoulders(guide,palm_mask,42,(.50,-.53))-posed
shape=np.array(states["Basis"])
transfer_correction(shape,delta,rotations,np.flatnonzero(palm_mask))
actor.shape_key_add(name="PalmElbow").data.foreach_set("co",shape.astype(np.float32).ravel())


def hip_mask(sign):
    return np.array([.83*smooth((sign*x-.086)/.073)*smooth((.345-sign*x)/.059)
                     *smooth((z-.382)/.079)*smooth((.708-z)/.068)
                     *smooth((.051-y)/.097) for x,y,z in base])*pelvic_skin


hip_masks={side:hip_mask(sign) for side,sign in (("L",1),("R",-1))}
for side,phase in (("L",.77),("R",.27)):
    pose("walk",phase)
    posed,rotations=local_skin_state()
    mask=hip_masks[side]
    shape=np.array(states["Basis"])
    fair_roots(shape,posed,rotations)
    guide=posed.copy()
    for i in np.flatnonzero(mask):
        matrix=sum(w*rotations[n] for n,w in weights[i].items())
        guide[i]+=.82*mask[i]*(matrix@(shape[i]-states["Basis"][i]))
    delta=guide+relax_shoulders(guide,mask,60,(.51,-.53))-posed
    shape=np.array(states["Basis"])
    transfer_correction(shape,delta,rotations,np.flatnonzero(mask))
    actor.shape_key_add(name="WalkHip"+side).data.foreach_set("co",shape.astype(np.float32).ravel())

for step,key in enumerate(run_joint_keys):
    pose("run",step/len(run_joint_keys))
    bpy.context.view_layer.update()
    posed=np.empty((len(base),3),dtype=np.float32)
    actor.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices.foreach_get("co",posed.ravel())
    rotations={n:np.asarray((rig.pose.bones[n].matrix@rig.data.bones[n].matrix_local.inverted()).to_3x3())
               for n in bind_origins}
    shape=np.array(states["Basis"])
    for rows in knee_rings:
        fair_limb(shape,posed,rotations,rows,6,19)
    fair_roots(shape,posed,rotations)
    mask=hip_masks["L"]+hip_masks["R"]
    delta=.40*relax_shoulders(posed,mask,20,(.50,-.53))
    transfer_correction(shape,delta,rotations,np.flatnonzero(mask))
    actor.shape_key_add(name=key).data.foreach_set("co",shape.astype(np.float32).ravel())

# Move iris vertices along the shared cornea without moving the eyelids.
neutral=np.asarray(states["Basis"])
lat,az=np.mgrid[0:41,0:80]
lat=(lat/40-.5)*PI;az=az*TAU/80
ix=np.cos(lat)*np.cos(az);iy=-np.cos(lat)*np.sin(az);iz=np.sin(lat)
for axis,yaw,pitch in (("Left",-.80,0),("Right",.80,0),("Up",0,.50),("Down",0,-.50),
                       ("LeftUp",-.71,.39),("LeftDown",-.71,-.39),
                       ("RightUp",.71,.39),("RightDown",.71,-.39)):
    yy=iy*cos(pitch)-iz*sin(pitch)
    zz=iz*cos(pitch)+iy*sin(pitch)
    xx,yy=ix*cos(yaw)+yy*sin(yaw),yy*cos(yaw)-ix*sin(yaw)
    row=(np.arcsin(np.clip(zz,-1,1))/PI+.5)*40
    col=np.mod(np.arctan2(-yy,xx),TAU)*80/TAU
    r=np.minimum(row.astype(int),39);c=col.astype(int)%80
    ry=(row-r)[:,:,None];cx=(col-np.floor(col))[:,:,None]
    for source,prefix in [("Basis","EyeLook")]:
        points=neutral.copy()
        for start in eye_grids:
            sl=slice(start,start+41*80)
            g=np.asarray(states[source][sl]).reshape(41,80,3)
            interp=(1-ry)*((1-cx)*g[r,c]+cx*g[r,(c+1)%80])+ry*((1-cx)*g[r+1,c]+cx*g[r+1,(c+1)%80])
            points[sl]+=(interp-g).reshape(-1,3)
        actor.shape_key_add(name=prefix+axis).data.foreach_set("co",points.astype(np.float32).ravel())
keys=actor.data.shape_keys

# Add the same small ring displacement to every existing target. This keeps
# the shared bind, skin weights and established pose offsets intact.
original_bind=neutral.astype(np.float32)
distal=np.array(sorted(forearm_fill))
padding=np.array([forearm_fill[i] for i in distal],np.float32)
coords=np.empty((len(base),3),np.float32)
for key in keys.key_blocks:
    key.data.foreach_get("co",coords.ravel())
    coords[distal]+=padding
    key.data.foreach_set("co",coords.ravel())
keys.key_blocks["Basis"].data.foreach_get("co",coords.ravel())
neutral=coords.copy()
arm_shape_rows=np.array(upper_arm_rings)
# The gesture's established left arm was authored before the radial fill.
# Cancel that fill on this sleeve at the held pose to preserve elbow clearance.
gesture_relief=np.zeros_like(neutral)
left_sleeve=arm_shape_rows[0,7:18].ravel()
gesture_relief[left_sleeve]=original_bind[left_sleeve]-neutral[left_sleeve]
actor.shape_key_add(name="PalmRadiusHold").data.foreach_set("co",(neutral+gesture_relief).ravel())
open_laugh_elbows=True

# Author the gesture correction on the already thickened, fully posed arm.
pose("palm_fist",22/CLIPS["palm_fist"])
posed,rotations=local_skin_state()
guide=posed.copy()
rows=arm_shape_rows[0]
gesture_outline=posed[rows].copy()
rounded=round_flexed_sleeve(posed,neutral,rows)
for j in range(3,18):
    guide[rows[j]]=rounded[j]
palm=keys.key_blocks["PalmElbow"]
palm.data.foreach_get("co",coords.ravel())
transfer_correction(coords,guide-posed,rotations,arm_shape_rows[0,3:18].ravel())
palm.data.foreach_set("co",coords.ravel())

sleeve_mask=np.zeros(len(base))
for rows in arm_shape_rows:
    for i,row in enumerate(rows):
        sleeve_mask[row]=smooth((i-2)/4.5)*smooth((18-i)/5)
patch=np.flatnonzero(sleeve_mask)
shapes=[]
for frame in (132,142,160):
    pose("laugh",frame/CLIPS["laugh"])
    posed,rotations=local_skin_state()
    guide=posed.copy()
    for rows in arm_shape_rows:
        guide[rows]=round_flexed_sleeve(posed,neutral,rows)
    target=np.zeros_like(neutral)
    transfer_correction(target,guide-posed,rotations,patch)
    shapes.append(target)
shapes=np.asarray(shapes)
shapes=limit_sleeve_folds(shapes,neutral,original_bind,sleeve_mask)
for name,target in zip(laugh_arm_keys,shapes):
    actor.shape_key_add(name=name).data.foreach_set("co",(neutral+target).ravel())

def fair_exported_elbow(clip, channels, frames, rings):
    # Work on the actual engine triangles. The frozen mesh has collapsed and
    # reconnected edges in the elbow; nominal neighbouring rings miss them.
    if protected:
        doc,binary=split_glb(protected)
        part=doc["meshes"][0]["primitives"][0]
        co=accessor(doc,binary,part["attributes"]["POSITION"])
        bind=neutral if "LaughArmSmooth" in doc["meshes"][0]["extras"]["targetNames"] else original_bind
        lookup=KDTree(len(bind))
        for i,p in enumerate(bind): lookup.insert(p,i)
        lookup.balance()
        ids=np.array([lookup.find((x,-z,y))[1] for x,y,z in co])
        faces=ids[accessor(doc,binary,part["indices"]).reshape(-1,3)]
    else:
        mesh.calc_loop_triangles()
        faces=np.array([t.vertices[:] for t in mesh.loop_triangles])
    movable=np.isin(faces,rings[:,3:18].ravel())
    faces=faces[movable.any(axis=1)]
    vertices=np.unique(faces)
    faces=np.searchsorted(vertices,faces)
    edges=np.unique(np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
    adjacent=[[] for i in vertices]
    for a,b in edges:
        adjacent[a].append(b)
        adjacent[b].append(a)
    width=max(map(len,adjacent))
    neighbors=np.array([ns+[i]*(width-len(ns)) for i,ns in enumerate(adjacent)])
    degree=np.array([len(ns) for ns in adjacent])
    taper=np.zeros(len(neutral))
    for group in rings:
        for j,row in enumerate(group):
            taper[row]=smooth((j-2)/3)*smooth((18-j)/3)
    strength=taper[vertices][None,:,None]
    bones=list(bind_origins)
    bind=np.array([[weights[i].get(n,0.) for n in bones] for i in vertices])
    W,P,M=[],[],[]
    for frame in frames:
        pose(clip,frame/CLIPS[clip])
        points,rotations=local_skin_state()
        P.append(points[vertices])
        M.append((bind@np.array([rotations[n].ravel() for n in bones])).reshape(-1,3,3))
        W.append([keys.key_blocks[name].value for name in channels])
    W,P,M=np.array(W),np.array(P),np.array(M)
    inverse=np.linalg.inv(M)
    importance=np.array([5. if clip=="laugh" and f in (132,142,160) else 1. for f in frames])
    fit=np.linalg.pinv(W*importance[:,None])*importance[None,:]
    total=np.zeros((len(channels),len(vertices),3))
    for step in [0.52]*26+[0.52,-0.40]*16:
        offset=(W@total.reshape(len(channels),-1)).reshape(P.shape)
        current=P+np.einsum("fvij,fvj->fvi",M,offset)
        lap=(current[:,neighbors].sum(axis=2)-width*current)/degree[None,:,None]
        local=np.einsum("fvij,fvj->fvi",inverse,lap)*strength
        total+=step*(fit@local.reshape(len(W),-1)).reshape(total.shape)
    for name,offset in zip(channels,total):
        block=keys.key_blocks[name]
        block.data.foreach_get("co",coords.ravel())
        coords[vertices]+=offset
        block.data.foreach_set("co",coords.ravel())

fair_exported_elbow("laugh",laugh_arm_keys,[127,129,131,132,134,138,142,150,154,157,160,162,164],arm_shape_rows)
fair_exported_elbow("palm_fist",["PalmElbow"],[18,22,28,34],arm_shape_rows[:1])

# Preserve the gesture's full outside contour after evening out the short edges.
pose("palm_fist",22/CLIPS["palm_fist"])
posed,rotations=local_skin_state()
rows=arm_shape_rows[0]
field=posed[rows]
centers=field.mean(axis=1,keepdims=True)
prior=gesture_outline.mean(axis=1,keepdims=True)
width=np.mean(np.linalg.norm(field-centers,axis=2),axis=1)
old_width=np.mean(np.linalg.norm(gesture_outline-prior,axis=2),axis=1)
restore=.48*(prior-centers)+(field-centers)*np.clip(old_width/width-1.,0.,.10)[:,None,None]
for _ in range(5):
    restore[1:-1]=.5*restore[1:-1]+.25*(restore[:-2]+restore[2:])
extra=np.zeros_like(posed)
for j,row in enumerate(rows):
    extra[row]=restore[j]*smooth((j-2)/4)*smooth((18-j)/4)
palm.data.foreach_get("co",coords.ravel())
transfer_correction(coords,extra,rotations,rows[3:18].ravel())
palm.data.foreach_set("co",coords.ravel())

timed_sleeve=True
actions={}
for name,period in CLIPS.items():
    actions[name]=[]
    for owner,suffix in ((rig,"pose"),(keys,"face")):
        action=bpy.data.actions.new(name+"."+suffix)
        owner.animation_data_create().action=action
        actions[name].append(action)
    for tick in range(period+1):
        pose(name,tick/period)
        if name!="laugh":
            assert all(keys.key_blocks[key].value==0. for key in laugh_arm_keys), (name,tick)
        if name!="palm_fist":
            assert keys.key_blocks["PalmElbow"].value==0., (name,tick)
        for bone in rig.pose.bones:
            bone.keyframe_insert(data_path="rotation_quaternion",frame=tick+1,group=bone.name)
        for part in ("hips","arm.L","arm.R"):
            rig.pose.bones[part].keyframe_insert(data_path="location",frame=tick+1,group=part)
        for key in list(keys.key_blocks)[1:]:
            if not key.name.startswith("EyeLook"):
                key.keyframe_insert(data_path="value",frame=tick+1)
    for owner,action in zip((rig,keys),actions[name]):
        stash(owner,name,action)


def activate(name):
    for owner,action in zip((rig,keys),actions[name]):
        owner.animation_data.action=action
        owner.animation_data.action_slot=action.slots[0]
    scene.frame_start,scene.frame_end=1,CLIPS[name]
    scene.frame_set(1)


pose("idle",0)
for obj in (rig,actor):
    obj.select_set(True)
bpy.ops.export_scene.gltf(filepath=str(OUT/"奶蛙.glb"),use_selection=True,
    export_animation_mode="ACTIONS",export_merge_animation="NLA_TRACK",export_anim_single_armature=False,
    export_anim_slide_to_zero=True,
    export_normals=True,export_skins=True,export_morph_normal=True,
    export_morph=True,export_morph_animation=True,
    export_vertex_color="NAME",export_vertex_color_name="Skin",export_optimize_animation_size=False)

bake(OUT/"奶蛙.glb",rig,actor,neutral,weights,pose,bpy.context.view_layer.update,
     protected=protected,original=original_bind,distal=distal,sleeve_mask=sleeve_mask,sleeve_rows=arm_shape_rows)
pose("idle",0)


def look(obj,target):
    obj.rotation_euler=(V(target)-obj.location).to_track_quat("-Z","Y").to_euler()


def studio():
    scene.world=bpy.data.worlds.new("柔光")
    scene.world.use_nodes=True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value=(.96,.96,.94,1)
    world_tree=scene.world.node_tree
    view_strength=world_tree.nodes.new("ShaderNodeMath")
    view_strength.operation="MULTIPLY_ADD"
    view_strength.inputs[1].default_value=.93
    view_strength.inputs[2].default_value=.17
    world_tree.links.new(world_tree.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"],view_strength.inputs[0])
    world_tree.links.new(view_strength.outputs[0],world_tree.nodes["Background"].inputs[1])
    bpy.ops.mesh.primitive_plane_add(size=200,location=(0,0,.005))
    plane=bpy.context.object
    plane.name="预览地面"
    mat=bpy.data.materials.new("暖白地面")
    mat.use_nodes=True
    floor_shader=mat.node_tree.nodes.get("Principled BSDF")
    floor_shader.inputs["Base Color"].default_value=(.92,.905,.86,1)
    floor_shader.inputs["Emission Color"].default_value=(1.,.99,.96,1)
    # Retain a white cyclorama without lighting the belly and shadows from below.
    rays=mat.node_tree.nodes.new("ShaderNodeLightPath")
    mat.node_tree.links.new(rays.outputs["Is Camera Ray"],floor_shader.inputs["Emission Strength"])
    plane.data.materials.append(mat)
    for name,pos,power,size in (("主柔光",(1.9,-2.8,4.8),330,2.1),("补光",(-2.6,-3,2.4),58,3.1),("轮廓光",(-1,2.1,3.9),190,2.4)):
        lamp=bpy.data.lights.new(name,"AREA")
        lamp.energy,lamp.shape,lamp.size=power,"DISK",size
        obj=bpy.data.objects.new(name,lamp)
        scene.collection.objects.link(obj)
        obj.location=pos
        look(obj,(0,0,.8))
        follow=obj.constraints.new("COPY_LOCATION")
        follow.target,follow.subtarget=rig,"hips"
        follow.use_offset=True
        follow.use_z=False
    cam=bpy.data.objects.new("预览相机",bpy.data.cameras.new("预览相机"))
    scene.collection.objects.link(cam)
    cam.data.type="ORTHO"
    cam.data.ortho_scale=1.98
    cam.location=(4.6,-2.8,1.60)
    look(cam,(0,-.025,.81))
    scene.camera=cam
    scene.render.engine="CYCLES"
    scene.cycles.samples=12
    scene.cycles.use_denoising=True
    scene.render.resolution_x=scene.render.resolution_y=640
    scene.render.resolution_percentage=100
    scene.view_settings.view_transform="Khronos PBR Neutral"
    scene.view_settings.exposure=-.22
    for area in bpy.context.screen.areas:
        if area.type=="VIEW_3D":
            area.spaces.active.region_3d.view_perspective="CAMERA"
            area.spaces.active.shading.color_type="VERTEX"
            area.spaces.active.overlay.show_overlays=False
    for ob in bpy.context.selected_objects:
        ob.select_set(False)
    rig.select_set(True)
    bpy.context.view_layer.objects.active=rig


studio()
activate("idle")
scene.render.image_settings.file_format="PNG"
playlist=[("idle","原片站姿",1),("walk","走路",3),("run","马路蹦跑",4),
          ("stifle","同桌憋笑",1),("laugh","捧腹大笑",1)]
if "stumble" in CLIPS:
    playlist.append(("stumble","踉跄、撑地、翻倒",1))
playlist.append(("palm_fist","上掌下拳",1))
for owner in (rig,keys):
    owner.animation_data.action=None
    owner.animation_data.nla_tracks.new().name="连续动作预览"
frame=1
for clip,label,repeat in playlist:
    if clip=="palm_fist":
        # The preceding clip ends supine, eight metres from its start. Give
        # its endpoint its own frame instead of sharing the new marker.
        frame+=1
    end=31 if clip=="idle" else CLIPS[clip]+1
    scene.timeline_markers.new(label,frame=frame)
    for owner,action in zip((rig,keys),actions[clip]):
        track=owner.animation_data.nla_tracks[-1]
        strip=track.strips.new(clip,frame,action)
        strip.action_slot=action.slots[0]
        strip.action_frame_end=end
        strip.repeat=repeat
        strip.extrapolation="NOTHING"
    cam=scene.camera
    cam.data.ortho_scale={"stifle":.92,"stumble":2.20}.get(clip,1.98)
    cam.data.keyframe_insert(data_path="ortho_scale",frame=frame)
    cam_pos=V((4.6,-2.8,1.60) if clip=="idle" else (2.72,-4.43,1.08) if clip=="stifle" else
              (3.65,-3.85,1.60) if clip in ("walk","run","stumble") else
              (.745,-5.3,1.30) if clip=="palm_fist" else (1.75,-5.3,1.62))
    target=V((0,-.085,1.34) if clip=="stifle" else (0,-.025,.81))
    camera_ticks=range(end-1) if clip=="stumble" else (0,)
    if clip=="laugh":
        # The knees and head travel past the standing frame as the character
        # lands on its back. Follow the whole silhouette into the recovery.
        fall_tick=round((13.17-LAUGH_BEATS[0][0])*FPS)
        camera_ticks=(0,*range(fall_tick,end-1))
    for i in camera_ticks:
        offset=V((0,0,0))
        if clip=="stumble":
            scene.frame_set(frame+i)
            pelvis=rig.pose.bones["hips"].head-hips
            offset=V((pelvis.x,pelvis.y,.46*min(0,pelvis.z)))
        elif clip=="laugh" and i:
            scene.frame_set(frame+i)
            evaluated=actor.evaluated_get(bpy.context.evaluated_depsgraph_get())
            center=sum((evaluated.matrix_world@V(c) for c in evaluated.bound_box),V((0,0,0)))/8
            offset=(center-target)*smooth((i-fall_tick)/6)
        cam.location=cam_pos+offset
        look(cam,target+offset)
        cam.keyframe_insert(data_path="location",frame=frame+i)
        cam.keyframe_insert(data_path="rotation_euler",frame=frame+i)
    frame+=(end-1)*repeat
face_start=scene.timeline_markers["同桌憋笑"].frame
lights=[]
for name,pos,power,size in (("主柔光",(-2.3,-.9,4.4),235,1.85),("补光",(2.8,-2.4,2.0),27,3.2),
                           ("轮廓光",(1.5,1.9,3.6),320,1.55)):
    obj=bpy.data.objects[name]
    initial=(obj.location.copy(),obj.rotation_euler.copy(),obj.data.energy,obj.data.size)
    for tick in (1,face_start,face_start+CLIPS["stifle"]):
        if tick==face_start:
            obj.location=pos
            look(obj,(0,-.04,1.3))
            obj.data.energy,obj.data.size=power,size
        else:
            obj.location,obj.rotation_euler,obj.data.energy,obj.data.size=initial
        for prop in ("location","rotation_euler"):
            obj.keyframe_insert(data_path=prop,frame=tick)
        for prop in ("energy","size"):
            obj.data.keyframe_insert(data_path=prop,frame=tick)
    lights.extend((obj,obj.data))
for animated in (cam,cam.data,*lights):
    for layer in animated.animation_data.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fc in bag.fcurves:
                    for k in fc.keyframe_points:
                        k.interpolation="CONSTANT"
scene.frame_start,scene.frame_end=1,frame
scene.frame_set(scene.timeline_markers["上掌下拳"].frame+18)
# Open on the held gesture with an orbit pivot at the middle of the figure.
bpy.data.objects["预览地面"].hide_set(True)
for area in bpy.context.screen.areas:
    if area.type=="VIEW_3D":
        view=area.spaces.active.region_3d
        view.view_perspective="ORTHO"
        view.view_location=(0,-.055,.81)
        view.view_distance=2.55
        view.view_rotation=scene.camera.rotation_euler.to_quaternion()
bpy.context.preferences.filepaths.save_version=0
# The original .blend also serves as the frozen source of the campus statue.
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/"奶蛙·引擎修订.blend"),compress=True)
if "--preview" in sys.argv:
    scene.frame_set(7)
    scene.render.filepath=str(OUT/"奶蛙预览.png")
    bpy.ops.render.render(write_still=True)

