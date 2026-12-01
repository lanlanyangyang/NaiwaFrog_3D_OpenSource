"""Bake posed joint shading into standard glTF NORMAL morph deltas."""
import json
import hashlib
from pathlib import Path
import struct

import numpy as np
from mathutils.kdtree import KDTree


def fair_triangulation(tri, samples, rest, joint_skin):
    """Choose diagonals and contract short edges only if the worst sampled bends improve."""
    tri=tri.copy()
    x,y,z=rest[tri].mean(axis=1).T
    area=np.flatnonzero(joint_skin[tri].all(axis=1)&(abs(x)>.07)
                        &(((z>.33)&(z<.62))|((z>.95)&(z<1.29))))
    points=np.asarray(samples,np.float32)
    def bends(faces):
        p,q,r=points[:,faces].transpose(2,0,1,3)
        n=np.cross(q-p,r-p)
        length=np.linalg.norm(n,axis=2)
        n/=np.maximum(1e-12,length[:,:,None])
        edges=np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
        key=edges[:,0].astype(np.int64)*len(rest)+edges[:,1]
        order=key.argsort()
        i=np.flatnonzero(np.diff(key[order])==0)
        a,b=np.tile(np.arange(len(faces)),3)[order[i]],np.tile(np.arange(len(faces)),3)[order[i+1]]
        dot=(n[:,a]*n[:,b]).sum(axis=2)
        dot[(length[:,a]<1e-9)|(length[:,b]<1e-9)]=1
        return dot,edges[order[i]],a,b
    def score(dots):
        return (int((dots<-.90).sum()),int((dots<-.55).sum()),float(np.minimum(dots+.55,0).sum()*-1))
    for _ in range(32):
        active=area[tri[area,0]>=0]
        dots,edges,first,second=bends(tri[active])
        bad=np.flatnonzero(dots.min(axis=0)<-.90)
        if not len(bad): break
        changed=False
        used=set()
        for e in bad:
            i,j=active[first[e]],active[second[e]]
            u,v=map(int,edges[e])
            if u in used or v in used: continue
            # Compare the complete one-ring of the operation, plus its outer edges.
            patch_verts=np.unique(tri[[i,j]])
            if min(patch_verts)<0 or len(patch_verts)!=4 or used.intersection(patch_verts): continue
            ring=np.flatnonzero(np.isin(tri,patch_verts).any(axis=1))
            local=np.flatnonzero(np.isin(tri,np.unique(tri[ring])).any(axis=1)&(tri[:,0]>=0))
            orig=tri[local]
            score0=best=score(bends(orig)[0])
            winner=None
            options=[]
            a,b,c=np.roll(tri[i],-int(np.where(tri[i]==u)[0][0]))
            if b!=v: a,b,c=c,a,b
            d=next(k for k in tri[j] if k not in (a,b))
            if not ((orig==c).any(axis=1)&(orig==d).any(axis=1)).any():
                flip=orig.copy()
                flip[local.searchsorted([i,j])]=[[c,a,d],[c,d,b]]
                options.append(flip)
            for a in patch_verts:
                for b in patch_verts:
                    if a==b or np.linalg.norm(rest[a]-rest[b])>.020 or np.linalg.norm(points[:,a]-points[:,b],axis=1).max()>.032: continue
                    af=orig[(orig==a).any(axis=1)]
                    bf=orig[(orig==b).any(axis=1)]
                    if len(af[(af==b).any(axis=1)])!=2 or len(set(af.ravel())&set(bf.ravel()))!=4:continue
                    collapse=orig.copy()
                    collapse[collapse==a]=b
                    lost=(collapse[:,0]==collapse[:,1])|(collapse[:,1]==collapse[:,2])|(collapse[:,2]==collapse[:,0])
                    collapse[lost]=-1
                    options.append(collapse)
            for option in options:
                s=score(bends(option[option[:,0]>=0])[0])
                if s<best:
                    winner,best=option,s
            if winner is not None and best[0]<score0[0]:
                tri[local]=winner
                used.update(np.unique(orig))
                changed=True
        if not changed: break
    return tri[tri[:,0]>=0]


def split_glb(path):
    raw=path.read_bytes()
    size=struct.unpack_from("<I",raw,12)[0]
    return json.loads(raw[20:20+size]),bytearray(raw[28+size:])


def accessor(doc,binary,index):
    a=doc["accessors"][index]
    dtype={5121:"u1",5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]]
    width={"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4,"MAT4":16}[a["type"]]
    def view(part,typ,n):
        b=doc["bufferViews"][part["bufferView"]]
        assert "byteStride" not in b
        return np.frombuffer(binary,typ,n,b.get("byteOffset",0)+part.get("byteOffset",0))
    result=np.zeros((a["count"],width),dtype)
    if "bufferView" in a:
        result[:]=view(a,dtype,width*len(result)).reshape(-1,width)
    if "sparse" in a:
        s=a["sparse"]
        i=s["indices"]
        ids=view(i,{5121:"u1",5123:"<u2",5125:"<u4"}[i["componentType"]],s["count"])
        result[ids]=view(s["values"],dtype,width*len(ids)).reshape(-1,width)
    return result


def bake(path, rig, actor, rest, bindings, pose, update, *, protected=None, original=None,
         distal=None, sleeve_mask=None, sleeve_rows=None):
    doc,binary=split_glb(protected or path)
    def vectors(index):
        return accessor(doc,binary,index)

    def append(data):
        binary.extend(b"\0"*(-len(binary)%4))
        start=len(binary)
        binary.extend(data.tobytes())
        doc["bufferViews"].append(dict(buffer=0,byteOffset=start,byteLength=len(binary)-start))
        return len(doc["bufferViews"])-1

    def replace(index,values):
        a=doc["accessors"][index]
        values=values.astype("<f4")
        ids=np.flatnonzero(values.any(axis=1))
        a.pop("sparse",None)
        a.pop("byteOffset",None)
        if len(ids)*16<len(values)*12:
            a.pop("bufferView",None)
            a["sparse"]=dict(count=len(ids),indices=dict(bufferView=append(ids.astype("<u4")),componentType=5125),
                             values=dict(bufferView=append(values[ids])))
        else:
            a["bufferView"]=append(values)
        a["min"]=values.min(axis=0).tolist()
        a["max"]=values.max(axis=0).tolist()

    def xyz(v):
        return np.column_stack((v[:,0],-v[:,2],v[:,1]))
    def gl(v):
        return np.column_stack((v[:,0],v[:,2],-v[:,1]))
    mesh_doc=doc["meshes"][0]
    prim=mesh_doc["primitives"][0]
    names=mesh_doc["extras"]["targetNames"]
    isolated=protected and "LaughArmSmooth" in names
    tree=KDTree(len(rest))
    for i,p in enumerate(original if protected and not isolated else rest): tree.insert(p,i)
    tree.balance()
    if isolated:
        generated,source=split_glb(path)
        # Channel node indices need not coincide between different glTF exports.
        def rotations(root,clip):
            anim=next(a for a in root["animations"] if a["name"]==clip)
            return {root["nodes"][c["target"]["node"]]["name"]:anim["samplers"][c["sampler"]]
                    for c in anim["channels"] if c["target"]["path"]=="rotation"}
        old=rotations(doc,"laugh")
        current=rotations(generated,"laugh")
        for name in old:
            if name.split(".")[0] not in ("arm","forearm","hand","arm_twist","forearm_twist","elbow"):
                continue
            first,second=old[name],current[name]
            assert np.array_equal(vectors(first["input"]),accessor(generated,source,second["input"]))
            q=vectors(first["output"]).copy()
            src=accessor(generated,source,second["output"])
            frames=np.rint(vectors(first["input"]).ravel()*24)
            selected=(frames>124)&(frames<166)
            edited=src[selected].copy()
            edited[(q[selected]*edited).sum(axis=1)<0]*=-1
            q[selected]=edited
            # Always give this sampler a private output accessor.
            first["output"]=len(doc["accessors"])
            doc["accessors"].append(dict(componentType=5126,type="VEC4",count=len(q)))
            replace(first["output"],q)
        # Only the three isolated laugh curves get the new transition envelope.
        def weight_sampler(animation):
            c=next(c for c in animation["channels"] if c["target"]["path"]=="weights")
            return animation["samplers"][c["sampler"]]
        old_weights=weight_sampler(next(c for c in doc["animations"] if c["name"]=="laugh"))
        new_weights=weight_sampler(next(c for c in generated["animations"] if c["name"]=="laugh"))
        v=vectors(old_weights["output"]).reshape(-1,len(names))
        authored=generated["meshes"][0]["extras"]["targetNames"]
        sampled=accessor(generated,source,new_weights["output"]).reshape(-1,len(authored))
        for name in names:
            if name.startswith("LaughArmSmooth"):
                v[:,names.index(name)]=sampled[:,authored.index(name)]
        weights_access=doc["accessors"][old_weights["output"]]
        weights_access["bufferView"]=append(v.astype("<f4"))
        weights_access.pop("byteOffset",None)
        weights_access.pop("sparse",None)
        for primitive in mesh_doc["primitives"]:
            points=xyz(vectors(primitive["attributes"]["POSITION"]))
            mapping=np.array([tree.find(p)[1] for p in points])
            assert np.max(np.linalg.norm(rest[mapping]-points,axis=1))<1.e-5
            for k,name in enumerate(names):
                if not (name.startswith("LaughArmSmooth") or name=="PalmElbow"): continue
                shape=np.empty_like(rest)
                actor.data.shape_keys.key_blocks[name].data.foreach_get("co",shape.ravel())
                index=primitive["targets"][k]["POSITION"]
                v=vectors(index).copy()
                region=sleeve_mask[mapping]>0
                if name=="PalmElbow": region &= points[:,0]>0
                v[region]=gl(shape[mapping[region]]-rest[mapping[region]])
                replace(index,v)
    elif protected:
        generated,source=split_glb(path)
        authored=generated["meshes"][0]["extras"]["targetNames"]
        added=[name for name in authored if name.startswith("LaughArmSmooth") or name=="PalmRadiusHold"]
        assert len(added)==4 and not set(added).intersection(names)
        old_count=len(names)
        names.extend(added)
        mesh_doc["weights"].extend([0.]*len(added))
        for node in doc["nodes"]:
            if node.get("mesh")==0 and "weights" in node:
                node["weights"].extend([0.]*len(added))
        for primitive in mesh_doc["primitives"]:
            attr=primitive["attributes"]["POSITION"]
            original_pos=vectors(attr)
            mapping=np.array([tree.find(p)[1] for p in xyz(original_pos)])
            assert np.max(np.linalg.norm(original[mapping]-xyz(original_pos),axis=1))<1.e-5
            changed=np.isin(mapping,distal)
            if changed.any():
                new_pos=original_pos.copy()
                new_pos[changed]+=gl(rest[mapping[changed]]-original[mapping[changed]])
                replace(attr,new_pos)
            for name in added:
                block=actor.data.shape_keys.key_blocks[name]
                shape=np.empty_like(rest)
                block.data.foreach_get("co",shape.ravel())
                target={}
                for kind,values in (("POSITION",gl(shape[mapping]-rest[mapping])),("NORMAL",np.zeros_like(original_pos))):
                    index=len(doc["accessors"])
                    doc["accessors"].append(dict(componentType=5126,type="VEC3",count=len(values)))
                    replace(index,values)
                    target[kind]=index
                primitive["targets"].append(target)
        for clip in doc["animations"]:
            current=next(a for a in generated["animations"] if a["name"]==clip["name"])
            def sampler(clip):
                channel=next(c for c in clip["channels"] if c["target"]["path"]=="weights")
                return clip["samplers"][channel["sampler"]]
            old,sampled=sampler(clip),sampler(current)
            assert np.array_equal(vectors(old["input"]),accessor(generated,source,sampled["input"]))
            weights=vectors(old["output"]).reshape(-1,old_count)
            extra=accessor(generated,source,sampled["output"]).reshape(-1,len(authored))
            extra=extra[:,[authored.index(n) for n in added]]
            values=np.concatenate((weights,extra),axis=1)
            old["output"]=len(doc["accessors"])
            doc["accessors"].append(dict(bufferView=append(values.astype("<f4")),componentType=5126,
                                         type="SCALAR",count=values.size,min=[float(values.min())],max=[float(values.max())]))
    new=[k for k,n in enumerate(names) if n.startswith("LaughArmSmooth")]
    keys=[k for k,n in enumerate(names) if n.startswith(("RunJoint","WalkHip","LaughArmSmooth"))
          or n in ("LaughAxilla","PalmElbow")]
    points=xyz(vectors(prim["attributes"]["POSITION"]))
    if protected:
        olddoc,oldbin=split_glb(protected)
        oldprim=olddoc["meshes"][0]["primitives"][0]
        oldpoints=xyz(accessor(olddoc,oldbin,oldprim["attributes"]["POSITION"]))
    else:
        oldpoints=points
    ids=np.array([tree.find(p)[1] for p in oldpoints])
    joint_skin=np.array([sum(w for n,w in bindings[i].items() if n.startswith("hand."))<.90 for i in ids])
    x,y,z=points.T
    def ramp(v): return np.clip(v,0,1)**2*(3-2*np.clip(v,0,1))
    mask=ramp((abs(x)-.085)/.09)*(ramp((z-.24)/.10)*ramp((.70-z)/.10)+ramp((z-.84)/.10)*ramp((1.34-z)/.10))
    mask*=joint_skin
    basis=vectors(prim["attributes"]["NORMAL"])
    targets=[vectors(t["NORMAL"]) for t in prim["targets"]]
    shoulders=sleeve_mask[ids]
    thickness=np.isin(ids,distal)
    if protected:
        keys=new+[names.index("PalmElbow")] if isolated else new
        mask=np.maximum(shoulders,thickness.astype(float))
    active=np.flatnonzero(mask>0)
    selected=ids[active]
    mat=rig.data.bones
    bones=[b.name for b in mat]
    influences=np.array([[bindings[i].get(b,0) for b in bones] for i in selected])
    mesh=actor.data
    mesh.calc_loop_triangles()
    triangles=np.empty(len(mesh.loop_triangles)*3,np.int32)
    mesh.loop_triangles.foreach_get("vertices",triangles)
    triangles=triangles.reshape(-1,3)
    edges=np.empty(2*len(mesh.edges),np.int32)
    mesh.edges.foreach_get("vertices",edges)
    a,b=np.vstack([edges.reshape(-1,2),edges.reshape(-1,2)[:,::-1]]).T
    roi=np.zeros(len(rest),bool)
    roi[selected]=True
    a,b=a[roi[a]],b[roi[a]]
    count=np.maximum(1,np.bincount(a,minlength=len(rest)))[:,None]
    old=np.array([xyz(t[active]) for t in targets])
    design=[]
    residual=[]
    anchor_normals={}
    samples=[rest[ids]]
    import bpy
    for clip,times in (("idle",[0]),("walk",np.arange(12)/12),("run",np.arange(12)/12),
                       ("palm_fist",np.union1d(np.arange(0,64,4),[22])/64),("stifle",[.375]),
                       ("laugh",np.array([52,118,124,128,132,136,140,142,148,152,156,160,164,168,175])/336)):
        if protected and clip!="laugh" and not (isolated and clip=="palm_fist"):
            continue
        for t in times:
            pose(clip,t)
            update()
            positions=np.empty((len(rest),3),np.float32)
            actor.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices.foreach_get("co",positions.ravel())
            samples.append(positions[ids])
            v0,v1,v2=positions[triangles].transpose(1,0,2)
            normals=np.cross(v1-v0,v2-v0)
            def unit(v): return v/np.maximum(1e-12,np.linalg.norm(v,axis=-1,keepdims=True))
            n=unit(np.stack([sum(np.bincount(i,weights=d,minlength=len(rest)) for i in triangles.T) for d in normals.T],axis=1))
            for _ in range(34):
                mean=np.stack([np.bincount(a,weights=d[b],minlength=len(rest)) for d in n.T],axis=1)/count
                n[roi]=.28*n[roi]+.72*mean[roi]
            if isolated:
                # The anatomical rings give a stable normal through the elbow
                # even when the original triangulation has a short diagonal.
                for rows in (sleeve_rows if clip=="laugh" else sleeve_rows[:1]):
                    field=positions[rows].copy()
                    for _ in range(16):
                        field[1:-1]=.40*field[1:-1]+.23*(field[:-2]+field[2:])+.07*(np.roll(field[1:-1],1,axis=1)+np.roll(field[1:-1],-1,axis=1))
                    along=np.gradient(field,axis=0)
                    around=np.roll(field,-1,axis=1)-np.roll(field,1,axis=1)
                    normals=unit(np.cross(around,along))
                    radial=field-field.mean(axis=1,keepdims=True)
                    if np.median(np.sum(normals*radial,axis=2))<0.: normals=-normals
                    if clip=="palm_fist":
                        # A smooth centreline gives one continuous normal field
                        # on either side of the irregular triangles at the elbow.
                        centers=field.mean(axis=1)
                        arc=np.r_[0.,np.linalg.norm(np.diff(centers,axis=0),axis=1).cumsum()]
                        u=arc/arc[-1]
                        curve=np.polynomial.polynomial.polyfit(u,centers,3)
                        c1=np.polynomial.polynomial.polyder(curve)
                        c2=np.polynomial.polynomial.polyder(c1)
                        evaluate=lambda c,station:np.moveaxis(np.polynomial.polynomial.polyval(station,c),0,-1)
                        pos=positions[rows]
                        station=np.broadcast_to(u[:,None],pos.shape[:2]).copy()
                        for _ in range(5):
                            r=evaluate(curve,station)-pos
                            v=evaluate(c1,station)
                            divisor=(v*v+r*evaluate(c2,station)).sum(axis=2)
                            station=np.clip(station-(r*v).sum(axis=2)/np.maximum(divisor,.002),-.18,1.18)
                        radial=unit(pos-evaluate(curve,station))
                        radius=np.linalg.norm(pos-evaluate(curve,station),axis=2).mean(axis=1)
                        slope=np.polynomial.polynomial.polyder(np.polynomial.polynomial.polyfit(u,radius,2))
                        tip=np.polynomial.polynomial.polyval(station,slope)/np.maximum(.01,np.linalg.norm(evaluate(c1,station),axis=2))
                        normals=unit(radial-tip[:,:,None]*unit(evaluate(c1,station)))
                    n[rows]=normals
            matrices=np.array([np.array((rig.pose.bones[b].matrix@mat[b].matrix_local.inverted()).to_3x3()) for b in bones])
            skin=(influences@matrices.reshape(-1,9)).reshape(-1,3,3)
            desired=unit(np.linalg.solve(skin,unit(n[selected])[:,:,None])[:,:,0])
            w=np.array([mesh.shape_keys.key_blocks[k].value for k in names])
            if isolated:
                at=int(round(t*(336 if clip=="laugh" else 64)))
                key=({132:"LaughArmSmoothUp",142:"LaughArmSmooth",160:"LaughArmSmoothDown"}.get(at)
                     if clip=="laugh" else ("PalmElbow" if at==22 else None))
                if key:
                    k=names.index(key)
                    assert w[k]>.999
                    base_normal=xyz(basis[active])
                    other=np.einsum("k,kvc->vc",w,old)-w[k]*old[k]
                    anchor_normals[k]=gl(desired-base_normal-other)
            design.append(list(w[keys]) if protected else [1,*w[keys]])
            residual.append(desired-xyz(basis[active])-np.einsum("k,kvc->vc",w,old))
    A=np.array(design)
    delta=np.linalg.solve(A.T@A+.025*np.eye(A.shape[1]),A.T@np.reshape(residual,(len(A),-1))).reshape(-1,len(active),3)
    if not protected:
        basis[active]=unit(basis[active]+gl(delta[0])*mask[active,None])
        replace(prim["attributes"]["NORMAL"],basis)
    if isolated:
        # UE recomputes base normals and synthesizes normals on the old
        # position-only radius morph. Compensate only in the four local keys.
        with np.load(Path(__file__).with_name("肘部UE法线校准.npz")) as probe:
            digest=hashlib.sha256(vectors(prim["attributes"]["POSITION"]).tobytes()).hexdigest()
            assert digest==str(probe["position_sha256"]), "UE normal calibration is for a different bind mesh"
            for k in keys:
                adjustment=np.zeros_like(basis)
                adjustment[probe["indices"]]=probe[names[k]]
                anchor_normals[k]+=adjustment[active]
    for k,d in zip(keys,delta if protected else delta[1:]):
        region=shoulders if k in new else mask
        if isolated and names[k]=="PalmElbow": region=shoulders*(x>0)
        if isolated:
            blend=np.clip(region[active,None]*2.,0.,1.)
            targets[k][active]+=(anchor_normals[k]-targets[k][active])*blend
        else:
            targets[k][active]+=gl(d)*region[active,None]
        replace(prim["targets"][k]["NORMAL"],targets[k])
    # Test between the showcase poses too: the screw motion on the way back
    # from the laugh can fold a different triangle from the outward stroke.
    for clip,frames in (("walk",range(24)),("palm_fist",range(0,65,4)),("laugh",range(0,337,6))):
        period={"walk":24,"palm_fist":64,"laugh":336}[clip]
        for frame in (() if protected else frames):
            pose(clip,frame/period)
            update()
            positions=np.empty((len(rest),3),np.float32)
            actor.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices.foreach_get("co",positions.ravel())
            samples.append(positions[ids])
    index=doc["accessors"][prim["indices"]]
    view=doc["bufferViews"][index["bufferView"]]
    dtype={5123:"<u2",5125:"<u4"}[index["componentType"]]
    faces=np.frombuffer(binary,dtype,count=index["count"],offset=view.get("byteOffset",0)+index.get("byteOffset",0)).astype(np.int32).reshape(-1,3)
    if not protected:
        fixed=fair_triangulation(faces,samples,points,joint_skin)
        index["bufferView"]=append(fixed.astype(dtype))
        index["count"]=fixed.size
        index["min"],index["max"]=[int(fixed.min())],[int(fixed.max())]
    # Drop buffers superseded by newly baked morph normals.
    refs=[]
    for a in doc["accessors"]:
        if "bufferView" in a: refs.append(a)
        if "sparse" in a: refs.extend([a["sparse"]["indices"],a["sparse"]["values"]])
    assert not doc.get("images"), "character uses vertex paint"
    remap={}
    packed=bytearray()
    views=[]
    for ref in refs:
        old=ref["bufferView"]
        if old not in remap:
            view=dict(doc["bufferViews"][old])
            start=view.get("byteOffset",0)
            packed.extend(b"\0"*(-len(packed)%4))
            view["byteOffset"]=len(packed)
            packed.extend(binary[start:start+view["byteLength"]])
            remap[old]=len(views)
            views.append(view)
        ref["bufferView"]=remap[old]
    binary=packed
    binary.extend(b"\0"*(-len(binary)%4))
    doc["bufferViews"]=views
    doc["buffers"][0]["byteLength"]=len(binary)
    header=json.dumps(doc,ensure_ascii=False,separators=(",",":")).encode()
    header+=b" "*(-len(header)%4)
    path.write_bytes(struct.pack("<4sIIII",b"glTF",2,28+len(header)+len(binary),len(header),0x4e4f534a)+header+struct.pack("<II",len(binary),0x004e4942)+binary)
