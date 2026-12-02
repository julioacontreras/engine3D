#!/usr/bin/env python3
"""Downloads the rendering test assets into gitignored folders under examples/.

Test assets are for local testing only and are not stored in or distributed with the
repository. Every file is pinned by SHA256; a mismatch aborts.

    python3 -I tools/fetch_test_assets.py                 # download (about 60 MB)
    python3 -I tools/fetch_test_assets.py --ktx PATH/ktx  # also build KTX2 variants

Sources and licenses (recorded for reference; these files are not redistributed):
- Sponza, Khronos glTF-Sample-Assets commit 4995a638c96dbc94376d3d6164e70fee3ac7f7a2,
  https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza
  Model files: CRYENGINE Limited License Agreement (https://www.cryengine.com/ce-terms),
  copyright 2016 Crytek; metadata: CC-BY-4.0. -> examples/sponza/assets/Sponza/
- "Kloofendal 48d Partly Cloudy" 2k HDR, Poly Haven, Greg Zaal,
  https://polyhaven.com/a/kloofendal_48d_partly_cloudy, CC0 1.0. (The "pure sky" variant
  was rejected: its black lower hemisphere leaves downward-facing surfaces unlit.)
  -> examples/sponza/assets/kloofendal_48d_partly_cloudy_2k.hdr
- "Studio Small 09" 1k HDR, Poly Haven, https://polyhaven.com/a/studio_small_09, CC0 1.0.
  -> examples/hello/assets/environment/studio_small_09_1k.hdr
- Fox (animation test model: one skin of 24 joints, clips Survey, Walk, Run), Khronos
  glTF-Sample-Assets commit 4995a638c96dbc94376d3d6164e70fee3ac7f7a2,
  https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Fox
  Model: CC0 1.0 (low-poly fox by PixelMannen); rigging and animation: CC-BY 4.0 (@tomkranis
  on Sketchfab); glTF conversion: CC-BY 4.0 (@AsoboStudio and @scurest). Details in the
  downloaded LICENSE.md and README.md. -> examples/sponza/assets/Fox/
- CesiumMan (animation test model: 19 joints, one clip; vertex data is Z-up under a rotated
  armature), same commit, https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CesiumMan
  CC-BY 4.0, (c) Cesium; the Cesium logo on its texture is a trademark (excluded from the
  license). -> examples/sponza/assets/CesiumMan/

The animation models are downloaded next to Sponza (the gitignored download folder). When a
game folder examples/animation/ exists (it needs a .gitignore with "assets/"), they are copied
to examples/animation/assets/ as well. The Fox is also copied to examples/terrain/assets/ and
examples/ocean/assets/ (the walking character of those games). examples/ocean/assets/props/ also
gets a crate and a barrel that this script generates (simple glTF meshes with flat materials,
written here, nothing downloaded).

The files that examples/collector needs are also copied to examples/collector/assets/ (run
with --ktx first if you want it to use the KTX2 Sponza: it is copied when present).

--ktx: encodes every Sponza texture as KTX2 / Basis Universal UASTC (full mip chain, Zstd
supercompression; base color and emissive tagged sRGB, the rest linear) with the
KTX-Software `ktx` CLI and writes Sponza/Sponza_ktx2.gltf, which references them through
KHR_texture_basisu. The engine transcodes UASTC to ASTC 4x4 (Apple) or BC7 at load time.
Getting `ktx`: https://github.com/KhronosGroup/KTX-Software/releases, or
  conan install --requires=ktx/4.4.2 -o "ktx/*:tools=True" -s compiler.cppstd=17 \
      -s build_type=Release --build=missing --deployer=direct_deploy
(the KTX tools need C++17, so the engine's own Conan graph builds the library only).
"""
import argparse
import base64
import math
import struct
import concurrent.futures
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPONZA_COMMIT = "4995a638c96dbc94376d3d6164e70fee3ac7f7a2"
SPONZA_BASE = f"https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/{SPONZA_COMMIT}/Models/Sponza"
SPONZA_DIR = ROOT / "examples/sponza/assets/Sponza"
SAMPLE_BASE = f"https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/{SPONZA_COMMIT}/Models"
FOX_DIR = ROOT / "examples/sponza/assets/Fox"
CESIUM_MAN_DIR = ROOT / "examples/sponza/assets/CesiumMan"
POLYHAVEN = "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr"

# (url, destination, sha256)
FILES = [
    (f"{POLYHAVEN}/2k/kloofendal_48d_partly_cloudy_2k.hdr",
     ROOT / "examples/sponza/assets/kloofendal_48d_partly_cloudy_2k.hdr",
     "3fbd33f279f29bd64925c1dd3214fd46c627493d21f1100248b6b1098da4d06e"),
    (f"{POLYHAVEN}/1k/studio_small_09_1k.hdr",
     ROOT / "examples/hello/assets/environment/studio_small_09_1k.hdr",
     "e7cfda5f4e98e623db12b8bfd0184e048488e4855d9c83e2751fb44a32e80c45"),
    (f"{SPONZA_BASE}/LICENSE.md", SPONZA_DIR / "LICENSE.md",
     "5e81ddd42dc33f3f9c1c7733f6a606342e7103350dd6be9671f6947721e3496d"),
]
SPONZA_FILES = [
    ("10381718147657362067.jpg", "c119be5aae2419a8120fd17691033ca28e0b5546cef7e31d40f6dec1543affee"),
    ("10388182081421875623.jpg", "c915c9cc8be8f198ab1cc3bc68c2f6c694b88432f381a8f27935d480141ae8f5"),
    ("11474523244911310074.jpg", "23c32277c33d8eac091cd73daf81561ebe3640eede49b037546ed5c244a01347"),
    ("11490520546946913238.jpg", "98e4c4a091fea684cd693f3ae7ebe83e491969b501b4cd6e1fdd6a3cc1fa5cab"),
    ("11872827283454512094.jpg", "da2a0b308b4d6d57ffbcf4bb7509d4afe91156d5d86d0396e83d7cac883a4857"),
    ("11968150294050148237.jpg", "bee42826d56d3ff719c4908c11ef65584fbe19e08273862fde7ec1408e44ba25"),
    ("1219024358953944284.jpg", "9cbd61fcb8047f1c21450eff05207b29d71824edd75483267b5fbc2f7b21378c"),
    ("12501374198249454378.jpg", "fe640b8875c8ff04f4ec427274d2e799b703cff384b9c2dafef63b61d05f34fa"),
    ("13196865903111448057.jpg", "8c26ae9523cfae7a062fd074f74e0ddbb61630772f9a2130489e1d6e4724c38b"),
    ("13824894030729245199.jpg", "9158388312a76ba25a40d3b57978e1ace224882e53198a766494d98f9118aeba"),
    ("13982482287905699490.jpg", "b91209e6ede0b905565bd719d6e27533abc7a5930d031a454f9aae65771fc4b0"),
    ("14118779221266351425.jpg", "994ba4e063564d75350ceec1381347a620baef75f9ca689e28718a88c3e3bd88"),
    ("14170708867020035030.jpg", "55cbda42c13377a71cb8ee78406309e888f56bc85af9473ca84a6097f2252166"),
    ("14267839433702832875.jpg", "d14f693c5cf7d1e506865488fdb68daadd42bbdcb0c534e2f96ccfd747e46a60"),
    ("14650633544276105767.jpg", "e8b68080eb4c5709536dfb7858d595d51d4bb725003e11b0f383acf76a7e05a3"),
    ("15295713303328085182.jpg", "5bbd0cbf2da7416d5620514ebb0c4837b0ccc841b649cf4070281aa333ff8520"),
    ("15722799267630235092.jpg", "8511ada3c77ed171a21d58362d996b20cfa6c632fe4c95c3a8614e410e623a31"),
    ("16275776544635328252.png", "d6df943a0dcf535d9dfb009c2833e0c7dc21939cfe3a2c10316c552b3dc3441b"),
    ("16299174074766089871.jpg", "21d5f7ab6a7d05200b76165771fb3c5f14d006236a9dd27fff9eb92b69de4fa6"),
    ("16885566240357350108.jpg", "5562f0e76ca213d72295e48b8a14a59ee1971f58a47f95e5c022a4e78371c5aa"),
    ("17556969131407844942.jpg", "cb09708202859d08764601acc9c9ea3b5254b2c4fd39dcc6b6055768c77aee9b"),
    ("17876391417123941155.jpg", "005b774a968c1f6af00e4bf97afd668a6a045126a94f524df722ba19edc77d61"),
    ("2051777328469649772.jpg", "0f25b73991003300bd5e2c8fcbc46ec4e2788a8deb42321f575d5187aee21b85"),
    ("2185409758123873465.jpg", "88861c8c7f10517c1d7942f316aae3b74dc5b8ae2faa2021d9dfe9d2c09fb24f"),
    ("2299742237651021498.jpg", "da92fd0303571290c36b0f655f357fda77015b788613c65b18346480e1bd8324"),
    ("2374361008830720677.jpg", "782c48410db52360083719a48f8d15d29aa5cd4beeb817f1fd195083b2feb60a"),
    ("2411100444841994089.jpg", "12e1f2ea3c2714a6ec455fa8e623a702e33ef95765ebd09f7874a68fa55fd104"),
    ("2775690330959970771.jpg", "751606c94a5fe5bda3bf6709e7f6a74363bd7902bf2353d54e55ef3b50007487"),
    ("2969916736137545357.jpg", "dfa17f2dee2cd2d850585673d19d5cda477a63e21659b346d8730e80edd3b347"),
    ("332936164838540657.jpg", "782c48410db52360083719a48f8d15d29aa5cd4beeb817f1fd195083b2feb60a"),
    ("3371964815757888145.jpg", "d939d2e8bf11c2cf375154129f861b982c786b83db79cb9fde1a2b94b46caf62"),
    ("3455394979645218238.jpg", "967005ccfbf4d38f674df41aebb3e58ac1fdcd91f554ead7acfcc132372f8ec6"),
    ("3628158980083700836.jpg", "5a05dc004bbff7e6f89cffab57ae4f4fe2cf04dfbd22b52ec85cf17bf92c8855"),
    ("3827035219084910048.jpg", "1c2fc5ddaefc59763823f58d0450c00d114d89ab3d0ac395fd1316b664a8a56d"),
    ("4477655471536070370.jpg", "f0592537da8edc8476d9903f4ab1839d1a7ab0efa2507d303e8720b57bedf848"),
    ("4601176305987539675.jpg", "70eaa9efca842696271d2e4e04b1c77c087f8b5350d8d90940b800cc654b269a"),
    ("466164707995436622.jpg", "21bb124f5b5d4d5e9c8d9773cd31dedfc41b30eb302af36e7257cf930152908e"),
    ("4675343432951571524.jpg", "9d5fd79619a52db0232edb2287f5f05c0124c304355e3b035a4e48c0871090bf"),
    ("4871783166746854860.jpg", "259b6659cb2681e06ef04becd49298d379f2f25b2cc468acf0c2ade4d190637c"),
    ("4910669866631290573.jpg", "70eaa9efca842696271d2e4e04b1c77c087f8b5350d8d90940b800cc654b269a"),
    ("4975155472559461469.jpg", "fbdb7bcced57a005b84b4c3bbf744bae6309804cca51dabd9237e03a72fbc505"),
    ("5061699253647017043.png", "6fbdbf67d3501831ad3a4e2adbf3d27e4c3d13ba1d655e5861c3f39b5f899f65"),
    ("5792855332885324923.jpg", "9330cf1d51c8f6924b6c9ce09f2dedb21a82e1c7406c37d49ce95beca40bb3be"),
    ("5823059166183034438.jpg", "34b464edddbd2295b0ee23fa7a7a440a19456888c586acdc47032f841b302abd"),
    ("6047387724914829168.jpg", "c39c9f304c2605be791b4c0a58cd0f8eb20de2dd6a4a4af893c4eb112d158353"),
    ("6151467286084645207.jpg", "170f6c637ebd71a101244eb4d80c3dcf7063caf89e42053d3114d8aeca755cdf"),
    ("6593109234861095314.jpg", "70eaa9efca842696271d2e4e04b1c77c087f8b5350d8d90940b800cc654b269a"),
    ("6667038893015345571.jpg", "34f6408c6b8e8dc3c89d528e014ee3b254c7208c41339cfd15c4ae5151ad7cbe"),
    ("6772804448157695701.jpg", "1ea4f9bc86354d363ea8153df9b7593c3bd3da153c53b9624c1fd8a960cb3ebc"),
    ("7056944414013900257.jpg", "782c48410db52360083719a48f8d15d29aa5cd4beeb817f1fd195083b2feb60a"),
    ("715093869573992647.jpg", "d81efcb42b3a044595ca984cb46d941b159064bddae9a43ed8d9582db68d6b47"),
    ("7268504077753552595.jpg", "430758549ba2189d94f06abeaae092bfc0a1d8c22afc56f5caf3f99c5ee7407c"),
    ("7441062115984513793.jpg", "9edc7c1c73661658cd8ed7733728002d45fecd17cb37a962fb654ff1d8c1933d"),
    ("755318871556304029.jpg", "9f849f0510ca0df66ba1cba2380a6a1b481444d9e64b68da6b2ce202b54d9cec"),
    ("759203620573749278.jpg", "c76e66915ce3abaf2ce365b314cf1e1a95f77bd4791adebdad01ab5c93658d0a"),
    ("7645212358685992005.jpg", "da33886bb34e236f0ed9616ff40e87d87c4ab5ed458858e0d96839fa717978af"),
    ("7815564343179553343.jpg", "8ad0e8a9ca6de602225a527361bc718881de8741bc48927e27259a8803e7fed7"),
    ("8006627369776289000.png", "75328d1aac87f8539be2456e6a5392cef7c6d08476d75585eafcd334dbeee0c5"),
    ("8051790464816141987.jpg", "4f06c93f8e9f90be44a2e78847e57acec82bd793f58f7be7f86b088150730b88"),
    ("8114461559286000061.jpg", "06c6480e207ce64f9e7c08df3f7f21638da7da43f77682657f4c823acd8c81a5"),
    ("8481240838833932244.jpg", "1da7664b7b88ae58386a6e6b5eca2829537818061d704f002356d8fc483c1a28"),
    ("8503262930880235456.jpg", "c288a37ed8373d1132644873624b096a72ba81d03cda601e050a5de24ba13c39"),
    ("8747919177698443163.jpg", "8e90e94cadf80528a3df3496035d3c77900eba24d88b1c1d31c9dce77990fc44"),
    ("8750083169368950601.jpg", "73a94a12fb0a9ab4c75e40996c9a2d49ac45ac18a8c8ae81d5ceb1c8ae52d6dc"),
    ("8773302468495022225.jpg", "dc5bf5f3091b548f1dfe40410b1aa1e2e55d82e2d77ba57dbd1f92955a0d8ff8"),
    ("8783994986360286082.jpg", "93d495e33d754c5723c910e322ac94108fc753b65af082a19be5252905aa741b"),
    ("9288698199695299068.jpg", "7f55814430f289e89c7d675c3db925eee904fbc566ff83f4b49904de53138e98"),
    ("9916269861720640319.jpg", "81b21b9352f1fb9ccfeaf237f8547b985ddbf0cfd7ade7a4a8670b73a72b2cb5"),
    ("Sponza.bin", "fdbdbfb6a76edeb6626f28a1401bc1536bb1c864131a64e90fbc3df2d2d191bd"),
    ("Sponza.gltf", "646c10cbc8fab990ca29f363e90e2d65155f3a3569506852eb1434a9465b9501"),
    ("white.png", "e2ab2939dda535ad28779e41c20c98368f630f29c5824a0a5a430f47b3b6da12"),
]
FILES += [(f"{SPONZA_BASE}/glTF/{name}", SPONZA_DIR / name, digest) for name, digest in SPONZA_FILES]
ANIMATION_FILES = [
    ("Fox/glTF/Fox.gltf", FOX_DIR / "Fox.gltf", "6ddcabf511c0257b87dedf6ac51f1bdb6f21e570eee5fa7c4fa6162d055cb002"),
    ("Fox/glTF/Fox.bin", FOX_DIR / "Fox.bin", "c7d0d8de28a84d5b25623037f88e063e1502495a2ee6c55f182c61161ad12f80"),
    ("Fox/glTF/Texture.png", FOX_DIR / "Texture.png", "61c8b109ee7f8bf262791933380fafb1465f7b51cbe6472c2d21eff0b31f83a1"),
    ("Fox/LICENSE.md", FOX_DIR / "LICENSE.md", "9ddaa2edd6a8f72117eec9709d38cd7d284f61f77752d342c32c828e61f78eae"),
    ("Fox/README.md", FOX_DIR / "README.md", "cf767a7943b12f3af0ea14a1b18947a45ed7a03c3e722678df33854d97df0f88"),
    ("CesiumMan/glTF/CesiumMan.gltf", CESIUM_MAN_DIR / "CesiumMan.gltf",
     "bbb66a129c906e015620197b683edbc6e7a27510169ffa5adec2114046f14919"),
    ("CesiumMan/glTF/CesiumMan_data.bin", CESIUM_MAN_DIR / "CesiumMan_data.bin",
     "2115d3c8df0519cea62f7def76d66d2346c5ac2216319859d3c79e3784dafd3f"),
    ("CesiumMan/glTF/CesiumMan_img0.jpg", CESIUM_MAN_DIR / "CesiumMan_img0.jpg",
     "35d278c7b7b0b9e22881b2c435e41ce8659f230c776ef8780b4a5087abbefaa1"),
    ("CesiumMan/LICENSE.md", CESIUM_MAN_DIR / "LICENSE.md",
     "709e02749c7c904c480d98f883cae63046f589031b5f22249544b13c159eedf6"),
]
FILES += [(f"{SAMPLE_BASE}/{src}", dest, digest) for src, dest, digest in ANIMATION_FILES]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(item):
    url, dest, digest = item
    if dest.is_file() and sha256(dest) == digest:
        return f"ok      {dest.relative_to(ROOT)}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    actual = sha256(tmp)
    if actual != digest:
        tmp.unlink()
        raise RuntimeError(f"SHA256 mismatch for {url}: expected {digest}, got {actual}")
    tmp.replace(dest)
    return f"fetched {dest.relative_to(ROOT)}"


def place_collector_assets():
    """examples/collector/assets/ gets copies of the files the collector game needs (gitignored)."""
    dest = ROOT / "examples/collector/assets"
    sponza = dest / "Sponza"
    sponza.mkdir(parents=True, exist_ok=True)
    for src in SPONZA_DIR.iterdir():  # Sponza.gltf/.bin, textures, and Sponza_ktx2.gltf and *.ktx2 if built
        if src.is_file():
            shutil.copy2(src, sponza / src.name)
    shutil.copy2(ROOT / "examples/sponza/assets/kloofendal_48d_partly_cloudy_2k.hdr", dest)
    bottle = dest / "WaterBottle"
    bottle.mkdir(exist_ok=True)
    for name in ("WaterBottle.glb", "LICENSE.txt"):
        shutil.copy2(ROOT / "examples/hello/assets/WaterBottle" / name, bottle / name)
    print("placed examples/collector/assets/")


def place_effects_assets():
    """examples/effects/assets/ gets Sponza and the sky (gitignored)."""
    dest = ROOT / "examples/effects/assets"
    sponza = dest / "Sponza"
    sponza.mkdir(parents=True, exist_ok=True)
    for src in SPONZA_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, sponza / src.name)
    shutil.copy2(ROOT / "examples/sponza/assets/kloofendal_48d_partly_cloudy_2k.hdr", dest)
    print("placed examples/effects/assets/")


def place_animation_assets():
    """examples/animation/assets/ gets the animated models, Sponza and the sky, if that game folder exists (gitignored there)."""
    game = ROOT / "examples/animation"
    if not (game / "game.json").is_file():
        return
    sponza = game / "assets" / "Sponza"
    sponza.mkdir(parents=True, exist_ok=True)
    for src in SPONZA_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, sponza / src.name)
    shutil.copy2(ROOT / "examples/sponza/assets/kloofendal_48d_partly_cloudy_2k.hdr", game / "assets")
    for src_dir in (FOX_DIR, CESIUM_MAN_DIR):
        dest = game / "assets" / src_dir.name
        dest.mkdir(parents=True, exist_ok=True)
        for src in src_dir.iterdir():
            if src.is_file():
                shutil.copy2(src, dest / src.name)
    print("placed examples/animation/assets/")


def build_ktx2(ktx):
    gltf_path = SPONZA_DIR / "Sponza.gltf"
    gltf = json.loads(gltf_path.read_text())

    def image_of(info):
        return gltf["textures"][info["index"]]["source"]

    srgb = set()
    normals = set()
    for m in gltf.get("materials", []):
        pbr = m.get("pbrMetallicRoughness", {})
        if "baseColorTexture" in pbr:
            srgb.add(image_of(pbr["baseColorTexture"]))
        if "emissiveTexture" in m:
            srgb.add(image_of(m["emissiveTexture"]))
        if "normalTexture" in m:
            normals.add(image_of(m["normalTexture"]))

    def encode(i):
        image = gltf["images"][i]
        src = SPONZA_DIR / image["uri"]
        dst = src.with_suffix(".ktx2")
        if dst.is_file() and dst.stat().st_mtime >= src.stat().st_mtime:
            return dst.name
        is_srgb = i in srgb
        cmd = [ktx, "create", "--format", "R8G8B8A8_SRGB" if is_srgb else "R8G8B8A8_UNORM",
               "--assign-tf", "srgb" if is_srgb else "linear", "--generate-mipmap",
               "--encode", "uastc", "--uastc-quality", "2", "--zstd", "18"]
        if i not in normals:
            # Rate-distortion optimization: smaller files, little visible loss on color and
            # packed metallic-roughness data. Normal maps keep full UASTC quality.
            cmd += ["--uastc-rdo", "--uastc-rdo-l", "0.5"]
        subprocess.run(cmd + [str(src), str(dst)], check=True)
        return dst.name

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        names = list(pool.map(encode, range(len(gltf["images"]))))
    for image, name in zip(gltf["images"], names):
        image["uri"] = name
        image["mimeType"] = "image/ktx2"
    for tex in gltf["textures"]:
        tex.setdefault("extensions", {})["KHR_texture_basisu"] = {"source": tex.pop("source")}
    for key in ("extensionsUsed", "extensionsRequired"):
        exts = gltf.setdefault(key, [])
        if "KHR_texture_basisu" not in exts:
            exts.append("KHR_texture_basisu")
    out = SPONZA_DIR / "Sponza_ktx2.gltf"
    out.write_text(json.dumps(gltf, indent=1))
    print(f"wrote {out.relative_to(ROOT)} ({len(names)} KTX2 textures)")


def place_terrain_assets():
    """examples/terrain/assets/ gets the Fox (the walking character), if that game folder exists (gitignored there)."""
    game = ROOT / "examples/terrain"
    if not (game / "game.json").is_file():
        return
    dest = game / "assets" / FOX_DIR.name
    dest.mkdir(parents=True, exist_ok=True)
    for src in FOX_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, dest / src.name)
    print("placed examples/terrain/assets/")


def write_prop_gltf(path, parts):
    """Writes a glTF with one mesh per part: (name, positions, normals, uvs, indices, material)."""
    buffer = bytearray()
    accessors, views, meshes, nodes, materials = [], [], [], [], []

    def add_view(data, target):
        while len(buffer) % 4:
            buffer.append(0)
        views.append({"buffer": 0, "byteOffset": len(buffer), "byteLength": len(data), "target": target})
        buffer.extend(data)
        return len(views) - 1

    for name, pos, nrm, uvs, idx, material in parts:
        base = len(accessors)
        lo = [min(p[i] for p in pos) for i in range(3)]
        hi = [max(p[i] for p in pos) for i in range(3)]
        accessors.append({"bufferView": add_view(b"".join(struct.pack("<3f", *p) for p in pos), 34962),
                          "componentType": 5126, "count": len(pos), "type": "VEC3", "min": lo, "max": hi})
        accessors.append({"bufferView": add_view(b"".join(struct.pack("<3f", *n) for n in nrm), 34962),
                          "componentType": 5126, "count": len(nrm), "type": "VEC3"})
        accessors.append({"bufferView": add_view(b"".join(struct.pack("<2f", *t) for t in uvs), 34962),
                          "componentType": 5126, "count": len(uvs), "type": "VEC2"})
        accessors.append({"bufferView": add_view(b"".join(struct.pack("<H", i) for i in idx), 34963),
                          "componentType": 5123, "count": len(idx), "type": "SCALAR"})
        materials.append(material)
        meshes.append({"name": name, "primitives": [{"attributes": {"POSITION": base, "NORMAL": base + 1,
                                                                    "TEXCOORD_0": base + 2},
                                                     "indices": base + 3, "material": len(materials) - 1}]})
        nodes.append({"name": name, "mesh": len(meshes) - 1})
    gltf = {"asset": {"version": "2.0", "generator": "tools/fetch_test_assets.py"},
            "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
            "materials": materials, "accessors": accessors, "bufferViews": views,
            "buffers": [{"byteLength": len(buffer),
                         "uri": "data:application/octet-stream;base64," + base64.b64encode(bytes(buffer)).decode()}]}
    path.write_text(json.dumps(gltf))


def box_part(name, half, center, material):
    pos, nrm, uvs, idx = [], [], [], []
    for axis in range(3):
        for sign in (1.0, -1.0):
            n = [0.0, 0.0, 0.0]
            n[axis] = sign
            u_axis, v_axis = [a for a in range(3) if a != axis]
            first = len(pos)
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = [0.0, 0.0, 0.0]
                p[axis] = sign * half[axis]
                p[u_axis] = du * half[u_axis] * (sign if axis != 1 else 1.0)
                p[v_axis] = dv * half[v_axis]
                pos.append([center[i] + p[i] for i in range(3)])
                nrm.append(n)
                uvs.append([(du + 1) * 0.5, (dv + 1) * 0.5])
            # Counter-clockwise seen from outside.
            a, b, c, d = first, first + 1, first + 2, first + 3
            e0 = [pos[b][i] - pos[a][i] for i in range(3)]
            e1 = [pos[c][i] - pos[a][i] for i in range(3)]
            cross = [e0[1] * e1[2] - e0[2] * e1[1], e0[2] * e1[0] - e0[0] * e1[2], e0[0] * e1[1] - e0[1] * e1[0]]
            if sum(cross[i] * n[i] for i in range(3)) > 0:
                idx += [a, b, c, a, c, d]
            else:
                idx += [a, c, b, a, d, c]
    return (name, pos, nrm, uvs, idx, material)


def cylinder_part(name, radius, y0, y1, segments, material, caps=True, bulge=0.0):
    pos, nrm, uvs, idx = [], [], [], []
    rings = 6
    for r in range(rings + 1):
        t = r / rings
        y = y0 + (y1 - y0) * t
        rad = radius * (1.0 + bulge * math.sin(math.pi * t))
        slope = -bulge * radius * math.pi * math.cos(math.pi * t) / (y1 - y0)
        for s in range(segments + 1):
            a = 2.0 * math.pi * s / segments
            pos.append([rad * math.cos(a), y, rad * math.sin(a)])
            ln = math.hypot(1.0, slope)
            nrm.append([math.cos(a) / ln, slope / ln, math.sin(a) / ln])
            uvs.append([s / segments, t])
    for r in range(rings):
        for s in range(segments):
            a = r * (segments + 1) + s
            b, c, d = a + 1, a + segments + 1, a + segments + 2
            idx += [a, c, b, b, c, d]
    if caps:
        for y, ny in ((y0, -1.0), (y1, 1.0)):
            centre = len(pos)
            pos.append([0.0, y, 0.0])
            nrm.append([0.0, ny, 0.0])
            uvs.append([0.5, 0.5])
            for s in range(segments + 1):
                a = 2.0 * math.pi * s / segments
                pos.append([radius * math.cos(a), y, radius * math.sin(a)])
                nrm.append([0.0, ny, 0.0])
                uvs.append([0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)])
            for s in range(segments):
                a, b = centre + 1 + s, centre + 2 + s
                idx += [centre, a, b] if ny < 0 else [centre, b, a]
    return (name, pos, nrm, uvs, idx, material)


def pbr(color, roughness, metallic=0.0):
    return {"pbrMetallicRoughness": {"baseColorFactor": color + [1.0], "roughnessFactor": roughness,
                                     "metallicFactor": metallic}}


def place_ocean_assets():
    """examples/ocean/assets/ gets the Fox and two generated props, if that game folder exists (gitignored there)."""
    game = ROOT / "examples/ocean"
    if not (game / "game.json").is_file():
        return
    dest = game / "assets" / FOX_DIR.name
    dest.mkdir(parents=True, exist_ok=True)
    for src in FOX_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, dest / src.name)
    props = game / "assets" / "props"
    props.mkdir(parents=True, exist_ok=True)
    # A 1 m wooden crate: planks of two shades and darker edge battens.
    wood, dark = pbr([0.45, 0.28, 0.13], 0.8), pbr([0.24, 0.14, 0.07], 0.85)
    crate = [box_part("body", [0.47, 0.47, 0.47], [0, 0, 0], wood)]
    for a in (-1, 1):
        for b in (-1, 1):
            crate.append(box_part("edge_y", [0.05, 0.5, 0.05], [a * 0.46, 0, b * 0.46], dark))
            crate.append(box_part("edge_x", [0.5, 0.05, 0.05], [0, a * 0.46, b * 0.46], dark))
            crate.append(box_part("edge_z", [0.05, 0.05, 0.5], [a * 0.46, b * 0.46, 0], dark))
    write_prop_gltf(props / "crate.gltf", crate)
    # A barrel 1 m tall, 0.6 m across: painted staves, steel hoops.
    paint, steel = pbr([0.55, 0.09, 0.05], 0.55), pbr([0.35, 0.35, 0.36], 0.4, 1.0)
    barrel = [cylinder_part("staves", 0.3, -0.5, 0.5, 32, paint, caps=True, bulge=0.08)]
    for y in (-0.38, -0.12, 0.12, 0.38):
        r = 0.3 * (1.0 + 0.08 * math.sin(math.pi * (y + 0.5))) + 0.006
        barrel.append(cylinder_part("hoop", r, y - 0.025, y + 0.025, 32, steel, caps=False))
    write_prop_gltf(props / "barrel.gltf", barrel)
    print("placed examples/ocean/assets/ (Fox, generated crate and barrel)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ktx", help="path to the KTX-Software `ktx` CLI; builds the KTX2 Sponza variant")
    args = ap.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for line in pool.map(fetch, FILES):
            print(line)
    if args.ktx:
        build_ktx2(args.ktx)
    place_collector_assets()
    place_effects_assets()
    place_animation_assets()
    place_terrain_assets()
    place_ocean_assets()
    return 0


if __name__ == "__main__":
    sys.exit(main())
