"""Replay selected CUDA route, failed forecasts and controls as an advisory lesson."""

import sys

from ironmule._experience_store import encode, sha

from . import dream_group_record as paired
from . import dream_offline_record as journal
from . import dream_pipeline444_audit as dispatch
from . import dream_pipeline448_decision as choose
from . import dream_pipeline448_probes as pressure
from . import dream_warp439_memory as prior
from .dream_match import need

study = choose.study
proof = study.proof
semantic = proof.earlier
ptx = semantic.ptx
link = study.link
p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "76e8d16e22d7998c2a74d8777625de44aafa2371b85edbb17207a9a12ce8fab5"
NAME = "pipeline449"
FROM = "warp439"
PREDECESSOR = "lesson439.json"
PRIOR_TRIAL = "attest436.json"
TRIAL = "attest448.json"
MODULES = (
    "pipeline449_memory",
    "group_record",
    "recall",
    "pipeline440",
    "pipeline440_build",
    "pipeline441",
    "pipeline442_correction",
    "pipeline442_receipts",
    "pipeline443",
    "pipeline444",
    "pipeline444_audit",
    "pipeline445_audit",
    "pipeline445_ir",
    "pipeline445_results",
    "pipeline446_activity",
    "pipeline446_audit",
    "pipeline446_faults",
    "pipeline446_ir",
    "pipeline446_repeat",
    "pipeline447_audit",
    "pipeline447_finish",
    "pipeline447_fold",
    "pipeline447_operands",
    "pipeline447_probes",
    "pipeline447_stores",
    "pipeline448_decision",
    "pipeline448_memory",
    "pipeline448_probes",
    "pipeline448_study",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "account422.json": "4f019df3e6c64aa6c452eaebdf5f247e89bc78bef56cc025de43cc32035a96aa",
    "addresses446.err.relative": "466b3d05745232e7fb8c4b1c28087062ca093fb62f39de4b473266d4b9919d64",
    "adjusted441.json": "4d88a07cd14bc1cb06cd8aabff9ed5c3a79b5cfa32ea8b705195687c14818f09",
    "archive442.py": "6580875749d3bd7cb3e8418bcd3430266bfcc05577d6b8712f25bbf0550ce6e3",
    "asm-j16p0.json": "1bee071f824c8c21d0a3a161edb7a50b6346238b8a2fd85d229c9f9367411e2a",
    "asm-j16p4.json": "102cdd14f1beb8906df0ed86ebccc81df98142ec9584f6a868b358d49380b735",
    "asm-j16x0.json": "1ad3db0ec12bd7d494a4664e7b3eafef976fbc91e50b0c3205b784d97b5b27d3",
    "asm-j16x4.json": "7ab50cf08d8456129aa26c04a8ddd29afe3ddd831c568e36bd199a8f0551a02a",
    "asm-j8p0.json": "8fa40221f62491d9fa41918230c3c7ec34fade8bd82efd541295c6c05e669534",
    "asm-j8p1.json": "e3d5d106e3715610020aed2759b2fd66a9c5211d66e017452be708509db6c574",
    "asm-j8p2.json": "0b0b0b58ab18ec7363b994b523c2fc2a5792b7e442ceda99423eb773fd0d1dd0",
    "asm-j8p3.json": "680393a71031b663046e421248ae28e3a1c5b452f677485386153b29af277dbe",
    "asm-j8p4.json": "b2bb4c1b93fb5c023b0c2a98c70a737e97bf9693e8c7a09cc3358f25b048d25c",
    "asm-j8x0.json": "97eaf60b184008a3dc4cb75ddd42e8c81ef8d3cd079c557dd5d24baefd0d3f84",
    "asm-j8x1.json": "65bc56a4e515ab16e058186420e6b7b0db414d590a1669e867f3f3339a0e2b1b",
    "asm-j8x2.json": "ab849af6c2e970ba6d9028d0b75ae726570f46230e5dd1844518533f9f54c145",
    "asm-j8x3.json": "8a87af6dff3b62bad7f28e1ee509589a0bb3dc405ae2b099ece737c8f101cd66",
    "asm-j8x4.json": "828df1234362f49382fcf43c2e95b4a7fc541cd21f98787ff7ce2baa00cdc6a0",
    "assembly441.z": "f1b03b3ebe5fda135a845662a2c6095dce81e5329aff39354cbc83d386d0dd44",
    "attest442.json": "9f99ea9c1034d31ed028bca70e29e3151ca1f955bdaa961da7088d21f13ec20d",
    "attest444.json": "339cc5e7734aad16527b24d978433fea70e82d11e30374de0dd26d2ccb75375a",
    "attest445.json": "cf9ffdf48c1b5578eb70e16a5f3d32a715a3c9c9bdb920ae3afa25a4c3d96e75",
    "attest445.py": "2d64b750e8f8bc89e7e905562baefa51574efc0ca1a249e9a8a35e8d9776e2e9",
    "attest446.json": "c83b7f74d510f4ac0246c2d2083711aa073a18d9694f7e008a07916eb464f11f",
    "attest446.py": "c3c3c463574964371f2a81d7d1c844ffebb466c4207a5eca8af35e1a786f1c2d",
    "attest447.json": "8d4084b1ad5d4e2d1e3eae440eaa193968157ccbf4df0997cc8e9d52f4153529",
    "attest447.py": "d2fd2f92835f91e8ea7e6383bfda9f6195d3c411d83b6bb1b00be920bd7b2cc7",
    "attest448.json": "c5a3d912a7ef8d098812ffc22599251dbe73a6e4d232e7f16310a3c8f865d699",
    "attest448.py": "2603ad2c5ebb6a451b773ade8415f6b82e74fb13aa3fe164d1b458710af8b2e3",
    "begin293.json": "1b790cddeee6121082c8b6143602c2395d82bd3d0138cc301406043f5de2e082",
    "begin418.json": "0f757f27826e462e6db1325ef391efd496f3fc5ef5d798a8839d3950070f3fdb",
    "begin419b.json": "87b2012960e39b3096c3e763aa9771871ccc18e2ee5ae509a280d10e20da11dd",
    "begin433.json": "fd5bce52a2cb8d10deb4d4c52da0cbcb90b9869d6bf4de6e54a88bde71c550df",
    "begin440.json": "a033aba9e54a96c2021faecd9db4c48415ec051b94ed7c5552d74962225cd373",
    "begin441.json": "92fd4b9d3be02ba650d8866144143fd814cb5cba561c28ee9cd47125f7749ac0",
    "build445.py": "0db12271a01f58a283bdc0c2eca20ad30ae86721a64c4ed64b013c9871fb5e24",
    "build446.err.relative": "96be126db9fbb8192643e24d79e1e99085d2d8ee45203e96b445371d4acf813a",
    "build446.py": "d728d836ca03adc9e1e4d0bbaf2754eb69b7aa10853b754558b2b9cf2f67e86a",
    "catalog432.json": "64f87ca036e33ca83f8d52fe10c8d029b2bbc300e65326b32dc5dccb82598a5a",
    "catalog440.json": "64f87ca036e33ca83f8d52fe10c8d029b2bbc300e65326b32dc5dccb82598a5a",
    "cc441.json": "072c76d22f2d56b1c52923315713f223b0f49aa87c99e01500fa72b05593af86",
    "check444.py": "7644e00c1d769bb3b296b9b3bdbc403767a3871f7f33d9f9688f7f434bf01250",
    "check445.z": "30faf68d779027a88f1cd489cfdbc69b0f53ccedbde4f3fc2b2e2ba4e4a02719",
    "check446.z": "4d7bf3b3f0115483116004530e08240d9305531984339c78d648aba44b67fddb",
    "checkpoints443.md": "4447d016eebacdd976b06c194e7f37f19107b68e3ab95e8c6195ea05cecb2bca",
    "collector442.json": "3b53eed3b29c08007ff281316d8272b8f8ba670a99cf1aa311f8cc6a8f8bfb21",
    "common.py": "1a9ce3da17303adffaaf0b70f5c2e38c865de4786c5c37ba8532eddcb1debef7",
    "complete443.py": "47943c065481f7b9db6148eb5b4a3eacd48dcac25dce149dec7983fd4e2faf9a",
    "controller442.py": "4c55d7ccbc4c715c53624a1db6b89f98e5170fb0428815dd989a8617991ea377",
    "copy448.py": "df342482acb464425a3707a0f94a95ebb362850293b263c69422802a188bb538",
    "correction441.md": "99941510744417d5e7d249aa92bcb6582d6e5e1cec4576050e1ccc39dc9ce6b1",
    "counter448.json": "9d7baa11f17dc463b755e912a81c840711a8d9e9e944acd0ad6d0dd5233b34e8",
    "counter448.log": "981615bf0db34fff0eb092003aa83ad343b8da9ad9e804406c050624dec29ff2",
    "cpp441.z": "24263d7889a2baf61fa40e671edec2806cf9c990a7097f63d963f1bda9734fa6",
    "decision438.md": "fd007be470642b5bf04b245d6a08ac7bf855cb67efa1a14b414a99514aaca407",
    "disasm440.err.relative": "360600659d32a4f1e2e52852bb686c381b88ed541b35b5188757ff52edfa63a5",
    "disasm440.py": "f34aaf550eb7d7e48a5243e8038e9294758831e8d9c9f7377885847a1788e722",
    "dispatch444.z": "e4fbe185aafea095931daebb58607ef363b47ac32a01057f7b800f1f5056a886",
    "entry-j16p0.z": "cebd845b5fdaf88a602eb086c1b911d01a746208befb2370e51ff25401361289",
    "entry-j16p4.z": "c5864def1b167c95b16a8a5e1d70b772dc0e442bd964eb787e2c2f8c17c1bf0f",
    "entry-j16x0.z": "9477dac783eff45d389a755713c5edda581420d72f33f282e70fd4695b9d11d6",
    "entry-j16x4.z": "2a6779839a9088114bbfd8c5669544ad07a81cacb805704cc5776a1bef2393b8",
    "entry-j8p0.z": "4b40ff8aea37a187a2526e5ff3a8f459ce9da5cca150f6d5fa15940f00163c64",
    "entry-j8p1.z": "99cd499219cf90f686d3647f6faea68758cca94012302d0be39c244061447aef",
    "entry-j8p2.z": "b5e2d8f5c1371b5444e3bb10f3895fa6e6f676ccdad45183017b3c6a902db6b6",
    "entry-j8p3.z": "07e6a0582940b74c293b1ed6226cf60dbac3545ed4d1397f3d93e0b388c51257",
    "entry-j8p4.z": "f60ce74fe163622853513db8384acb8d934b21ed49075c52b207bd516dd514d1",
    "entry-j8x0.z": "40c7f2f0b98b325342f3b4e042097cd432f4cdd23ac8ab22b619749254ed1c69",
    "entry-j8x1.z": "407c23190986b2ce1e9599ab20e9d9847041eb11ac754f3f023e015deb69d2c4",
    "entry-j8x2.z": "848aac1b9f7cf191ee9fa106b59ec1aace4a39cb656128a386f35e7c64c88360",
    "entry-j8x3.z": "e6208a17c2176385356cfa1a2a9633d55b57620329a76b78a0ba13a37900b067",
    "entry-j8x4.z": "f2756c7241a87340ff8949376486c47919e406ff423c7706a46e0121e98bcafe",
    "entry-packed.z": "572382272df23278b69203b6e94569c136be2dfe515692197338a7caacaec39b",
    "entry-wide.z": "419cba5947b4d24ce264ca6c9d3590c735489c8315c513243e09976dd950ce4e",
    "expected414.json": "dfb34f8690a07029dd29d49be10f94e7d7ceaa0122e386cf85720ad95968b957",
    "exposure437.json": "f04975b7ccfa3b7504aaab6b76aa0983be181f0b9ec7d38d0d74b702f3a06d35",
    "finish443.err.relative": "5a705cacf6056c2b93056c2e30335f50b9daf356265ed25a3a28d736e4e07395",
    "first443.monitor": "6bf5cac7965a4539c21abf00eea1a61b3e35a47d2b7ea2d2c00f199a6d5977d4",
    "first443.py": "ba58e420c9080a455d5bdbbd036060f014b799d0a441c9f1f1556ba314f0da4c",
    "forge440.py": "406509a5eb4eca8e2ea3809b36c7c1481a3a7a45f10e67d2d1dc2b9dcb713cb1",
    "future438.md": "0fdc13a74b6604591ccfa5845a5c1adc3e5a732f9eeef3411af024ceeece75a3",
    "harness444.py": "88647dacacb05fc1529d576de924ff9f3079e0b800be83b8e8e8ffcc93de700a",
    "header441.z": "c1cb662e876ae446962140f1f92a95813e6f29d1c182bc04f589d43982aa3a40",
    "host441.py": "517635d9ea46f8a86dfef3ea9bb6f0ab0966de83bad1d7e6447d9f143a535e0f",
    "images280.json": "8b343271a88c541ef6da77db07045f5e0e88fa2295321b0467b42592bd5cb23e",
    "images294.json": "162e6589e2011820f6fa4028a39f01ec5d22337746a0d6a53af4d583d2ff77b5",
    "interruption443.json": "d1c932ef96491c328fdce5a8469acb1de0ce1bd171dce331df22140213abcedf",
    "jobs442.json": "8473e9057d0c2cd2f311878c4e57bf8821309a242d6139c697d2099b20703190",
    "launch254.txt": "e31852cce8fea0559e6919c0260435b1641522358e1ddd2c4ce6a4c261940f34",
    "layout441.json": "271b18e459e6c268eb4f98c23b9225f049f3e0e8b43acdcb6f3633bfa76888ac",
    "learn448.log": "933eba4750338242e77f4be5b73806b12e4ae1d7cb57473e7060bde36159d526",
    "learn448.py": "98ccae4d420be4df3afb1d3c1e32046d763fb1d9876ff24f4b0838890ba66499",
    "learning448.json": "26de98e1892b37b9ea4e63cbbaf33a1ce0ce5d5060dfb5100e458eeda4b16dd4",
    "lesson291.json": "7010628da8ef3ff590dd55e4845cc3bcdb8b73c4b8aa55246dbbd66fb9050f04",
    "lesson439.json": "30a9eb4d08cc7a30a604ddc2135266e62d10405a9b92875a4b20866dffd853e7",
    "locked440.json": "68e30b9c8b56862b202d39282824ba0570afabe2cf7f647997ef62c104a3dca6",
    "machine416.json": "7243f3ab14e9173e799823bb19202a3316bc143bc90448c17bb0b6988cfb9c5e",
    "markers445.py": "f725965757ce3605be0e4f9722a5c373facbf568077b216ec65914b42c05cea7",
    "mismatch441.z": "a258b3f1e94a9c633b73e9f92f96958fea6c1c7972d4c15c72e85cc6c5fe0da5",
    "mmq-load-tiles.cuh": "2583bb2f978afafc8bbcd9cba40e4cd7c1abbecfaba1bfc93bb2b420ee31f283",
    "monitors442.json": "b86e261922040176b26be94d24e9131ed7161f34b28b9824a46494b4d6996c51",
    "native442.json": "6800c12831bce5418acb4446a4b3e88e9a69c1275c28720dfdadcc6f2917f79b",
    "negative445.err.relative": "67fe598fc03aa80e87b34fa49e462a59eaf37f65af79192298d60e25ad22573d",
    "negative445.log": "aa9ee34eb9cd1db1d2bd856edd8bef2628779046bc48a3927759576af97c4703",
    "negative445.py": "cb282da339e4b482054847f2f660e57a4970499083d20077b89b212a06d4fa21",
    "negative446.py": "d06eca27be574f9b639c2e8981beb372e4354d68a35163cd5e2297c89cc27b3f",
    "next438.json": "d939937b59c198fd9b560b9aeb89d007d18d8cb3d0308587ba08f0bc350b4b4b",
    "numeric445.py": "cbdf5e673310383387c7132244586e482f7de730d1eda7485c9f2c4250ab2bac",
    "observe446.py": "83f530fba574df0802ad79de72d2493cfce1422607e9ac39a119427cc214b0ba",
    "origin442.json": "559fee25d4523d4c7dbf683adb66199ef5ec23b0b0d7c749c89ee68c90cab296",
    "parent444.py": "b0bc1afaf89d7b4f6a99acd392f7bbc35a477a9959606554bdd8168f1a845a7f",
    "policy292.json": "aead6b704d3fd0a897213b8d34c111b1371f1c512aaecb4426a42da98098e42e",
    "policy410.json": "0b65994749745288a3aa872109d9d198f10ef063d639692c0f7bbc059a5bfbdf",
    "policy417.json": "05243a6cda20647b65a1f65191675f31c1dd3bb237e48bf92f1f780e812df5b6",
    "policy440.json": "d939937b59c198fd9b560b9aeb89d007d18d8cb3d0308587ba08f0bc350b4b4b",
    "pre292.md": "b058e1544ac9fc8d42f46d9b1b91ec8a883d431af05c18ba1fe0de40284f5c03",
    "predicted441.json": "e31abf3b897e7e15ceb07888779f0fdac177798371f870949f384fe53398f891",
    "private445.json": "dcd0a8f29239bddcce3b2fdda0d7f70e94c6bf0a36b96c9b10897973cbe6e7bd",
    "private446.json": "901f95c679f3b3f478dc8faf8983cbf4eb0c83210840d9eab1d2c348e314177a",
    "probes445.py": "9417d07ff6aeeb0815578ca36c9645b3c404fba90108aca7bb75910db12231f5",
    "protocol410.md": "a94a073d5f4a58c72ac486e1a3ebe3102225493518aa77b6a412cb4038346477",
    "protocol417.md": "94e89cdab1b1ad9c923c1e77de22f7f3a170e85f92c1cbc4a783068e6c90f47d",
    "protocol432.md": "95ac0f37b3c31dbad53c20ea082e34321922c658d4dd87d51c099d99b53cf3d9",
    "protocol440.md": "4f3f5a45e5503644c417e9f9c6d268d0290c357f389cc95eb4e27f8707543296",
    "protocol444.md": "432e001401edf2ac9016b656ec2001fc4f78d1f4ad3cb5d15a4182fd54e55764",
    "protocol445.md": "b6e7b19481a23eb96abc6611e04aecc47dc2d5e194a45f1c8b2bdb8ced0a8fa4",
    "protocol446.md": "6ed3cc5566ce4a73c1a48100a704335fad5268adb6b4a49d65c201f992572bc6",
    "released442.json": "ac6e86b64ca6c5a6658cac1b8c967d2edf20f02c858c4980cc353c5b2c6d0337",
    "reload446.md": "1f71c5b9cf31ce66f2ab1d217696c98898d1eefc073e4854b89eb5e442488787",
    "remaining443.py": "4973bfb010a9712ba8434f0d103ec110f6cc3077210bcced73c9640b0443e605",
    "repair442.py": "aa8476a701929a2557ed6fb1b630fa043921017947f7db43e4006ddf6b882e84",
    "restore440.py": "a0d91a47d0e8cea5ebe785996e55171159df90e514e54348c20b8284ce59e029",
    "restored440.json": "60bf7bd733abbd62db164c2735deb07ad32ada8beb6a99b6cf00e2630e965b9e",
    "review442.log": "bec3a64243caac125c74261d4b91c641165f9a60e075c495aa240ef1a05e833a",
    "review442.py": "91e015315d42603fb11c8ada98cbc4b784c3ee4430733eaffc7086c60f965c20",
    "review445.log": "b108d660e781b16774c60abb908687c8d8db5f63a34a9dcac5054b43994198b0",
    "review446.log": "f70493ccb4053a1f44d2ecbbf9dae0dd7e1a379b8ba7cef1951eda1b28d6580e",
    "review447.log": "170f9bef993a3208e1781b490d91b0455f115dec77eb9f02855543d2a60f1b37",
    "review448.log": "712116a29578983cd53bfd2ddf3f56a12fcc98aca34ba58d3ee09d990d9bdf5f",
    "sass-j16p0.z": "ca4b94da21d6b0dd70bb3e2ef3bc88a7fe72139b1a69a7cfa624e9c1ef839bf0",
    "sass-j16p4.z": "5bf4c891d51b7b9a171bdd010d4f955a6812fd9d51e55af79121d8acba361586",
    "sass-j16x0.z": "51898784904367e18d8455a99429e339e16276891b7b237a9e5505ca471ccebf",
    "sass-j16x4.z": "f52a6b51e767a10ed4c410a19357ee261c27f1958d2d5c6998aa6516f080beab",
    "sass-j8p0.z": "dcb97be5cf1e1523bd1ec878b995fd24822823dcd328a21a543aed30db717053",
    "sass-j8p1.z": "dcb97be5cf1e1523bd1ec878b995fd24822823dcd328a21a543aed30db717053",
    "sass-j8p2.z": "2c9429756956353ee9b5d4fa776e07b3b200e03cf72b4f8e950d762e863b6481",
    "sass-j8p3.z": "2b554c1c76b741570f1694bcef510fc530adac05e7a769d9bd54e30fe5ee576b",
    "sass-j8p4.z": "cebe496d1ee2ec31603bfac0d73c5c9593acc9198043df3c1bb0714db3656628",
    "sass-j8x0.z": "8a3d9f394c64ece4bc0a677f77001ee2d1ad2ec6aba41effeb9ea5a72570fde5",
    "sass-j8x1.z": "8a3d9f394c64ece4bc0a677f77001ee2d1ad2ec6aba41effeb9ea5a72570fde5",
    "sass-j8x2.z": "c911fa2bcf1823aaaad33b4b2785fae2b7ccec53158e7c3c0ca0c11db884703e",
    "sass-j8x3.z": "f292caf880e26d5233c6306aa249a3cb0ced981c5e400f9b01f6cfe7d1a50c03",
    "sass-j8x4.z": "e31a50bcfc356f0ab156fa86efacfe2cae1f4611ef6a35642dadd9dbb2931393",
    "sass-packed.z": "15d7a2b038e0af126f936a0b89e0c302afeeec1cb85ebb2f450e48def657873e",
    "sass-wide.z": "e05faf5427190a2e8aa022b7d1d13b5a79c22b5f814396c3aa967221074d5546",
    "selector444.txt": "d6da8e430c26fac3ffa1d426c1f1b6a395413fb3b7e40a4997333575ab48f29a",
    "signatures442.json": "17995bca1ffb5d5d075747aa959effbe9b6ea94772586434bc1c0ff125323d89",
    "smoke446.py": "347f7b4a15126672a8c8a3420427fbfb9310704e9b20b1fde9cdeb624b463c6c",
    "source_witness.json": "e75238a35b07e915fa91dd95388d92737f56bce9f81436327ab61141bfd38b96",
    "staged440.json": "7474dbf485771b500628256900f6588a138e8b06ce449f4181fb2fd67a104d62",
    "steps293.json": "80515da5a86d32dac7171913f8d28ed74ba72c18eabfacb0fcb58880e92dd7ec",
    "steps440.json": "e6355375fd6138f39cbeaae80c3037fe55e425bf8ec60681b653aaba672c100b",
    "stock293.z": "5d691ee26436e6b49c29f64e997f43621a26675183e2eb06f06119ab69ceff43",
    "treatments444.py": "5d3192288d8f9bafa2d3b395a28ad1da351e53df9b2deb7efc3eacdc974ab9f4",
    "unused410.json": "e91d8ddaa794ebf0c408ba585316e1c9564820472258b542104d722c8f6f07d7",
    "width443.json": "06d5a8dcf29fb70e526b58178bb14478dd1329ae776c6cb8a9694eda37407ad4",
    "workflow446.py": "ab00dbf730c2e92df5c1e272b04f5511f468e97a9ace598b8b1c5fe27081a838",
}
OTHER = {
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "ironmule/arrival_forecast.py": "cc92b38f93ca9ee741bbab9fdeda2f2a30ac629f1213c37d3e713ba534fa642a",
    "ironmule/arrival_plan.py": "60558ed010ac03ed7b21ef3f7663c2892e6f14e30ab985606f9c140c08845bb0",
    "ironmule/engine_deadlines.py": "0ceb4f38b19deff7b351c77d5f775641808342aab128772205126a594f62845b",
    "ironmule/engine_evidence.py": "0568c5392a64c86cd78e1be745338da46cdd29266ffff8efcef2e72c48caba65",
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "ironmule/ggml_engine.py": "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
    "ironmule/matrix_experiment.py": "c9d72173d29aeeba1ec0629f45423a3fd8f01b894420c852aa3a3b649ce4655b",
    "ironmule/matrix_layout.py": "2f362f45f39a07a22a80249874bb380011b4486d5547577a521b300f8a066e78",
    "ironmule/partition_probe.py": "c93bd275d5d59973beca883b583e6a8ac37c174f2b9c7e8ad5333927f57bef05",
    "ironmule/partition_reduction.py": "ab972effa3b394f4f92abe21d4bb9403195598c97bdbf9c0a28a5be9e8e9ce75",
    "ironmule/row_reuse.py": "590e620c12aff47dd38994958d619dc2969af44b2e1a64ddf2b24313992eddcf",
    "ironmule/row_rewrite.py": "5ce57371a8470cb3e9dfd340e31807bce203cfb6012cd7dca1d378b2d28e41c3",
    "ironmule/tile_flow.py": "a859d074873074d08314cfac87bde26415a3b736e90313514da08086af2c9f2c",
    "ironmule/tile_pipeline.py": "db339b721c26d468993d03aa68a7fff30a5b00cbdfb7ef17685a3e67577d7c0a",
    "ironmule/tile_tradeoff.py": "d370bdf73fa82667820b408471dcfe3697963ba9c7ba45b38b76a730bfed727e",
    "ironmule/trial_ablation.py": "7aaf349d4776b89d6830dd11b1446e74f29de9d84d2fd33fb1e82c24806bacf6",
    "ironmule/trial_book.py": "de61a3a078f5478f42fb3e7670a0be5e44d44455a40392b62f4f822b7aa0fecb",
    "ironmule/trial_coverage.py": "224fe900a44153fb98bd9570ea2af1198ede0ac85846366b6a8f806670a3bb0c",
    "ironmule/trial_curve.py": "340fdb7b701a37924aee1ad78a5b2c1ca8177f6262875869b3f0f6cf5c5d2a3f",
    "ironmule/trial_evidence.py": "03c2f2a108b98130b95d8715edfba6aa5297d89d84403f74163bf27c7f2990e5",
    "ironmule/trial_history.py": "245dc35fccd4dffc50af57b91b410c7ff5fcd8f52cc927c9a4cc6efadcca136b",
    "ironmule/trial_policy.py": "d48eb4e43f6ad5bff9f131026eb703b2168f997a8307c3ed5626821398f63b83",
    "ironmule/trial_repeats.py": "31d59c6b97f24e46369540c78fcddff189e596e6ed2d344672440c17efe6548a",
    "ironmule/trial_replay.py": "f186ca6faa174adfb25b6fb6ebc79ee456995bdb04ef3b57ad05c0a1aefc1681",
    "ironmule/trial_risk.py": "2a73266d5edf71a832a3a75d7bac4b2e8f16da0387eacd17d126cc8521f7d375",
    "ironmule/trial_tree.py": "69f50c304e8c04f25b936d717fd8c6e2a7c1151f8e2dac8e7726f7140f5c71b9",
    "ironmule/warp_exchange.py": "974801de07ee8ad578dd4f04cc80c835dbb2a11fa6f1f82d10ec3d4949fd7da7",
    "ironmule/window_exposure.py": "592fb2be0b48639751685aabb2ddf749079ae923b154875549c38249cbf30995",
    "lab/portable_gpu/dream_address329_memory.py": "b1fe11b01f2a254bb1776e4520eb38a27931adae47af3b294af848c1c4617c5d",
    "lab/portable_gpu/dream_ancestors333.py": "5d7393b17a0b9aade5bc27fe133b17deb7a98fa356df68a32512a9b75d54407f",
    "lab/portable_gpu/dream_bank276_verify.py": "2f3e7934299c730a6d48beadebb2c94d6577b87c45189dead6711efa6d769363",
    "lab/portable_gpu/dream_bank278.py": "c2d8db3ac7027953638cd6372b6df327994e156f41b9cdcf83106503df565d9b",
    "lab/portable_gpu/dream_bank280.py": "656daab09bf8dd4f4b39836efba3332c4305826c09b74965f34e3afb071e64b0",
    "lab/portable_gpu/dream_bank281.py": "91e1c0bdaf0dbc265f52ec72e7cc33bca56878fae6cf4f52d0273a38ad5ed004",
    "lab/portable_gpu/dream_census336.py": "1d665967cfc755442a4591ae15325b83795710f2d2535540c52f247008c43d43",
    "lab/portable_gpu/dream_census336_worker.py": "c8745c4006b1b4189f48108ee991c95dd9e75d93eff6011186e46d7e4e0613da",
    "lab/portable_gpu/dream_census337.py": "ca09e101fae3270aee6b42a0d31a0777243fe95ca54d73d3da40ab3d1b6d10bf",
    "lab/portable_gpu/dream_census337_archive.py": "06993b040cec5f92da4daa3d5c84581da66abcc8f742b54ed0132d73a92413ff",
    "lab/portable_gpu/dream_census337_check.py": "03401b5e99a4028415b58c6cc8d6d94bc13d547250d0d68b7ef7ecf048816047",
    "lab/portable_gpu/dream_census338.py": "a78cc5a28b389e24fa3809d9bf649e791f08bb527c1515bb2b89233a55f9a980",
    "lab/portable_gpu/dream_census339_memory.py": "125f87f591e5c98cd8003377242d77f17321756162db029b05a1e15f53346c7a",
    "lab/portable_gpu/dream_cold_archive.py": "2884e0a901722edb08f482eb594942edda33247133cde519d8d28884accc2496",
    "lab/portable_gpu/dream_colpair386_memory.py": "fe8682c5330b47a112bf67f62fc226e1daff0c3ca1c19ece10f34c37523876d9",
    "lab/portable_gpu/dream_colpair_archive.py": "6471a726462446513ebb586f8de01c17c806305cc17fd58a215c790436a1f4dc",
    "lab/portable_gpu/dream_colpair_book.py": "4b8205ed7c8e0daa269b28f8fc2034c0bb27c87d9427639edefa569bb816ae5a",
    "lab/portable_gpu/dream_colpair_cpu.py": "f054446accddca7fe80f55ebc6f5bc3cdffe953c3d9be337bc96c7f771e1f92b",
    "lab/portable_gpu/dream_colpair_ir.py": "5aa47111b5eb0ad820aee52f6c163e8aecda1f9f6446fa1e4a4bdfadba66a024",
    "lab/portable_gpu/dream_colpair_learn.py": "a1058eba81566e936d64a6b7973e36d2df2d54ff87513e159141353e9b9cb80d",
    "lab/portable_gpu/dream_colpair_study.py": "7ba4876002fdba5978f1efade03414ab6272b7fcc190ee2c7a22d220193fa139",
    "lab/portable_gpu/dream_colpair_verify.py": "c88332ea88bb2e9732cd7656c374bd288537dbb008f62fe93b0f6be6b2899ff8",
    "lab/portable_gpu/dream_colpair_work.py": "a6e2fd66ac9456e33f28dff136091efde6a81ab0ba34cff59e8ce1fa23b92c1f",
    "lab/portable_gpu/dream_colpair_worker.py": "c28195a18ede5deb531d6b7361cac4a22649f2290fc144d54a4f2bb09826009a",
    "lab/portable_gpu/dream_deadline_pressure.py": "8c57453ffaf052773126b2d54165408264825a6905299cea350382c32749ecea",
    "lab/portable_gpu/dream_dense349_memory.py": "fa19279b9463e2f025b9bd88c2bac573cc019f3655fbbfc92fa9ee8c76463ef1",
    "lab/portable_gpu/dream_dense_archive.py": "87abb475690ce2a9f5ff83c5de4bcdc04fa216be0299fae382696edc4361366b",
    "lab/portable_gpu/dream_dense_bound.py": "f815e582d5ac1c230120dc02f30ac74f1a8d2ffffc607f60efe9313739f1980b",
    "lab/portable_gpu/dream_dense_correction.py": "3e839dc4dd8bc439cb770e40d6ed8d652fdb30c713a5cbb6a6abdc8580a37b3c",
    "lab/portable_gpu/dream_dense_cpu.py": "fddefaf8771d6c7701c66f6448b7484e7d02d037d58794819a7d634391452e72",
    "lab/portable_gpu/dream_dense_forward.py": "32e92bf75b6dd5fa040905d9cef4c8546798247149ec4bd95360a869485369a5",
    "lab/portable_gpu/dream_dense_ir.py": "a42e13a93ca612ef6f6baff52b15175c547bbd74382f34b50cda279889fb6c39",
    "lab/portable_gpu/dream_dense_learning.py": "08c00f3473be1dbb435bfb6c5332aeb4977ce0a228b2edbe8bcd213dd7f62340",
    "lab/portable_gpu/dream_dense_live.py": "e1194500243e630060f430ca4f7c5a00ae7e32881d7d645b580da411b5475b3e",
    "lab/portable_gpu/dream_dense_live_archive.py": "a54af8100859298f58d345ec10847cbf77a253a70ee3e5914a11acf5eadde46d",
    "lab/portable_gpu/dream_dense_live_study.py": "fe1304875c068431aea602f3c40cf7e0423c9b93eac6f771815d4474d07aafd9",
    "lab/portable_gpu/dream_dense_live_verify.py": "72459e59052949cc63aa1a965fb8a68025083f8617ae31c9b8d480bdfaa30058",
    "lab/portable_gpu/dream_dense_progress.py": "fca9074dcdd14edba3af38178dfa4be0eb036919b50926dbae84ed59f7e1f4ee",
    "lab/portable_gpu/dream_dense_residual.py": "d60d0250e1bc19e777c8e7981d13576a82c5aab023aec72091b62afd1ab0f95a",
    "lab/portable_gpu/dream_dense_route.py": "f9fdec96a54a97037685aa9c4f2ce19172f7925dfd14d119c4b632839c909aee",
    "lab/portable_gpu/dream_dense_study.py": "2fb28520e65d98bc564c9bea149a0459a11c96d4c4eeb3e74b9286dc942b24c4",
    "lab/portable_gpu/dream_dense_tournament.py": "87b9f569970bfe9ebd57cebb09e8e2fcaaa50ef8f8af25c2a26243c1a17f6334",
    "lab/portable_gpu/dream_dense_unseen.py": "f1aa383fc798ec44b5863a2182df4c3041115b5f9a889b263f680c1952f1cc8c",
    "lab/portable_gpu/dream_dense_unseen_archive.py": "49b2356d2a52792011ec8eee53e5d167299bb8af3efb1735ec8c055bd249aa77",
    "lab/portable_gpu/dream_dense_verify.py": "4c7eadb3acc856a54c2900d6ff9819d7f9b6b39388732a9bae547ab84e805b10",
    "lab/portable_gpu/dream_dense_williams.py": "b8473c10a6415d73ffed70dbbcb1fb8a2396769d2563bbb739671463e5165e21",
    "lab/portable_gpu/dream_dense_worker.py": "b67fb0e0d381fa99fa3edb091a2dfcb7be0e41c2d9cc72d8fc486b2caff45522",
    "lab/portable_gpu/dream_device284.py": "84e51e6b0a12a7f4a05d7ea54a11fbff2cb8442e8d640716179a13910df95faf",
    "lab/portable_gpu/dream_envelope334.py": "9a0b12935ef0fcb1de0e7bd9e29510682e91d9f9aa520385d92fb6b9c65b6262",
    "lab/portable_gpu/dream_equal424_study.py": "0676b640431d9524ed9cdb42f48d494e0e0c4cb8fb5b3ca8550839f41872d336",
    "lab/portable_gpu/dream_equal424_worker.py": "9cf61d63eb7cca09dc3fa09eaebe7b90b2167605d56997b31f15990f2695c0f6",
    "lab/portable_gpu/dream_equal425_cpu.py": "2eae8f0e3f18e66062cdf7f1bf6865643812e89b1aeaa1e1a5e78685b03c0a44",
    "lab/portable_gpu/dream_equal425_ir.py": "47305ca3c6fd041f2a3340eb6ee8077039d4b2a11fb2961a6d1bf6fddf2b1ccd",
    "lab/portable_gpu/dream_equal426_score.py": "763920b8460a588cddd6f409af01fe09ea452fbb0452e9a8d93e3115e77e0527",
    "lab/portable_gpu/dream_equal426_study.py": "49ee6b0610879247f5a2f345c7bab98e04ec84b2a9bacbd37dc6cf5e633f5148",
    "lab/portable_gpu/dream_equal426_verify.py": "6eaf2df74e79e9dc69247f65617b069f83fb953f2380a224072ee08fd19a9d41",
    "lab/portable_gpu/dream_equal426_worker.py": "99798e82110de3d14e869c01701ffba18e4dc6ea1ad5ec79df2343c5fa5a4c9e",
    "lab/portable_gpu/dream_equal427_learn.py": "07f7ba933f0ef6dcde7834d3e6c0b0e6888ce45b69e3d8a80350a5687d6bd5ab",
    "lab/portable_gpu/dream_equal428_study.py": "44ba3b479950fc76777e94c44de6a030e9b2e6f9f0ce8f57ecc62a083b4753e5",
    "lab/portable_gpu/dream_equal428_verify.py": "bd091bd349784a548673cd8158bc615f6189f3d0e764f007af7dda7da6482b6a",
    "lab/portable_gpu/dream_equal428_worker.py": "5723364f9013972891caf16bf217711e0625584f2fedcf55280c402009b63762",
    "lab/portable_gpu/dream_equal429_score.py": "fb07026e1ec4d59e849269c4ac214d521bbd8dd5027d40d33231e44093c5ad74",
    "lab/portable_gpu/dream_equal430_bridge.py": "1de9f48de9cc32db610480fea2990effbd4f7b090fd181932c549e4fe639d104",
    "lab/portable_gpu/dream_equal430_faults.py": "a4f2716f877f1bfc8e26d9864bc9851475059c0cadd2b6b6c21874186bfdccae",
    "lab/portable_gpu/dream_equal431_inputs.py": "5be4fc6d2b793ec4b27445134599d0c5a4e5b42709f430635aaba56c12aee15f",
    "lab/portable_gpu/dream_equal431_memory.py": "3587cb75ce0d6ade8443f2aa76806265542c2c68303cbfd177e99298a23742ea",
    "lab/portable_gpu/dream_expert110_profile.py": "4830bad0292b8e0abfdd3cec161aea7dcb51a3e7d480a3facc3c7ac8c45d365d",
    "lab/portable_gpu/dream_expert110_split.py": "099e0b53807e0788e08f89476498dd0ee92d084b5cfe699d8de82e950eba726c",
    "lab/portable_gpu/dream_expert110_worker.py": "cc44d4c55f9dbf8fcbc3d44c66f234368020e4f070dc16565a40f32b9944982a",
    "lab/portable_gpu/dream_expert111_build.py": "a42a739a56fc6b9bba071651526680e2ea5747ce2e9d5503b53b8b6908f0d6c1",
    "lab/portable_gpu/dream_expert111_codegen.py": "23886a935671faa56eb77e402288c6b85e1292e7ad1fffbc8319c8b1b9e78fdc",
    "lab/portable_gpu/dream_group_record.py": "5ca1daf51ffb55d09fb085908cb8a662b6f5d5ed678f06135daab43d984c8451",
    "lab/portable_gpu/dream_header293.py": "216180e3a54cd1315b17323dcae9e480491dfa41617ff6ed211b33a588f4531e",
    "lab/portable_gpu/dream_header294.py": "3de47f7d35382a98fb09365bfb17d45795a56851be9bfa1b2f6bca7808df14be",
    "lab/portable_gpu/dream_header295.py": "137dfbce3174f8ae10fb4696e7cba41570ffb94dfe811d0e734c7550c59a5fed",
    "lab/portable_gpu/dream_header296.py": "6986e1df9fb3c160fd0aefbcf0482781558fa81f7b47ff718ab5230f5fba2795",
    "lab/portable_gpu/dream_header297_memory.py": "4956176217ad6f202150f0c6ff3bedfc65eb2ca82be8c864cd8540f6b699821d",
    "lab/portable_gpu/dream_historical.py": "910434a6cd5982d86e0ca231ddcefe5cb537ca1e11eb99c688d73f555ff37357",
    "lab/portable_gpu/dream_inner105_profile.py": "d3c1d02eaecef13ee6348093406212e1dcc2c7107dd6b8d00d9ec5c45feeedc4",
    "lab/portable_gpu/dream_inner105_sandbox.py": "f57fc6b9664c29e6d40ce1989f4cf1fbac41251ad6bd910184b59b1bb42fe946",
    "lab/portable_gpu/dream_inner105_trial.py": "6a7ab91ad98921067c5c61e0e687ba771ddf33b26af7211b613debfc0a0a4f00",
    "lab/portable_gpu/dream_joint359_memory.py": "6ddc7b53b523f6ed33520e6d9c8d7d60f8c49db60008e4239b21af4285cda9ea",
    "lab/portable_gpu/dream_joint_archive.py": "571034d90ca44170768ae7f5c8ce665fd6f8cad32f3f5756e3ee51ae6e303dbe",
    "lab/portable_gpu/dream_joint_cpu.py": "afda99b45fd4766348c1ba6dce9ecf1670516f83196d8a9a6d7562e5d42d50f8",
    "lab/portable_gpu/dream_joint_forecast.py": "977384d2c5ed9017eb062fec51f94d1c10879d162877501e18574d8d9f9107c3",
    "lab/portable_gpu/dream_joint_pressure.py": "384c028ea0a9216021f6b2f0cd186c2de49a5ec74ce0094daefd3b7c7d7fbd8e",
    "lab/portable_gpu/dream_joint_study.py": "20518e25a65df68efe509e560c951d185219a9aa36bf187a2241885b72faf264",
    "lab/portable_gpu/dream_joint_tail_risk.py": "4a6453a994a5e50c1c74262a6bbb7f022ce7579fee93f51a1443d08a18a17d04",
    "lab/portable_gpu/dream_joint_verify.py": "97ccc0b78c71ef52a1c6add6d54e1a6b17e28f4cc6071e6cf15df0b928d23ff0",
    "lab/portable_gpu/dream_joint_worker.py": "e2c025298e2837065a3001563f0b3517382db343debeeb10e990ec218b9ec6be",
    "lab/portable_gpu/dream_matrix410.py": "936a542f8794590a73758f22d37d973016f1fb00b95266e57fb37e4383b51983",
    "lab/portable_gpu/dream_matrix411.py": "ee7b8e1795d5959ae3485d39c310fe83f1cafb58e2c9a4a2be14f1b913915d45",
    "lab/portable_gpu/dream_matrix413_capture.py": "3fad8e8bd7bd10340424748eab67733f2f31206943ff503d6a462c9d438afeae",
    "lab/portable_gpu/dream_matrix413_verify.py": "cf3bb259c43725d7b0d7ac9ce57f01a66817d66d8fead6de904e33edea3766c5",
    "lab/portable_gpu/dream_matrix414_oracle.py": "5b05a02ba3a5291361bc637aa3c98047ba78b5ed788824e0596c0984f9dfc447",
    "lab/portable_gpu/dream_matrix415.cpp": "ecfa1500829b063aa63f06d17643b17d85b73f5e4d094d1c8272a3547ee01afa",
    "lab/portable_gpu/dream_matrix415.py": "21754071da6c266602ae71e962254e0467a137ba418a3f5da4a2b79129ee4a13",
    "lab/portable_gpu/dream_matrix416_addresses.py": "32b5aa1002982ac37f0fdfeec9e70f1f07df140f483f9c500737ffa7f25eee58",
    "lab/portable_gpu/dream_matrix416_profile.py": "e4708053f3c55c25690621fbce5d74af70c70f5c3dafe670d8c9cf8bbf310ddf",
    "lab/portable_gpu/dream_matrix416_reduce.py": "b5eb8e256480c378bb892682f861e9fe27c105a1d90a3706cacf5636d32f39d8",
    "lab/portable_gpu/dream_matrix417.py": "811ba3438ed6ce33c46da41817ec0fb892de65b08a4925a3dcb277505035e85b",
    "lab/portable_gpu/dream_matrix418.py": "e741888b4ea22ff3c44855781582d740973ce28ddd3cdd21cd72eaa3aa13d5ed",
    "lab/portable_gpu/dream_matrix419.py": "fd9a2177b276674917cd8caf2f46e939bc11667edc6fa52b518d11a8104dede0",
    "lab/portable_gpu/dream_matrix420.py": "ee1f1e244041f246398347cd54c527d7439d1c63d47fe054ed631e07801216e6",
    "lab/portable_gpu/dream_matrix420_receipts.py": "6839236dd2857a080ccb99f8749107668d33f46e0b28292b4b813b1275505bf3",
    "lab/portable_gpu/dream_matrix421_addresses.py": "202333427d2292a7720c1b4cacca48dac088380574703fe486a20af706c76f5f",
    "lab/portable_gpu/dream_matrix421_study.py": "ca1c568ac5480de7c7b03703e36b5e592c2b168248799d40485f88756316d26d",
    "lab/portable_gpu/dream_matrix423_memory.py": "eb3933f6ecc93d8887a92ebb0d40ed2f42e66480289f77449d60f30c0e5c7fa1",
    "lab/portable_gpu/dream_native_cpu.py": "009ef0e9e48626208aafc93d53ca5a24cf526268f8f9898301a2c1915e75a3de",
    "lab/portable_gpu/dream_offset402_memory.py": "e361bccb9849635c5919901afc8531fe60241557a509b55786d4c4d8db60c40d",
    "lab/portable_gpu/dream_offset_archive.py": "e85c9d5e33ed95ebba0f342f7e7db870fb2ab21dad1550854f75dd9f3013094d",
    "lab/portable_gpu/dream_offset_check.py": "7c2a3cf5b435436013ac6790351c4845fb94e9ff39a3024d701b146ad8be5b1a",
    "lab/portable_gpu/dream_offset_forecast.py": "0cbfdd383f327d1cac972887f2196a0b2681bbb5803c02652d97f6d765ee735f",
    "lab/portable_gpu/dream_offset_ledger.py": "d1faba94ba6678c52f5ad379b0e54cfb8b3eaa986e3947133cbf52fac9ecdd52",
    "lab/portable_gpu/dream_offset_score.py": "450497317a67647df393a7f37b8a87265326363d7404d1865289e50c7a2c0f71",
    "lab/portable_gpu/dream_offset_study.py": "bfb8d55be1e3fe4d791c5c45c8b09b5a202130df6e5478969e3be6db142e0208",
    "lab/portable_gpu/dream_offset_trace.py": "acce96859a3a164bd53c192ea488a405ed1b891c534e05f3225aed9bce4892c3",
    "lab/portable_gpu/dream_offset_worker.py": "830ccefc4d5501b951e1f797f7bdbd533ea2cf5bb10dbf34799652dc402ed487",
    "lab/portable_gpu/dream_output_audit.py": "43e5e9f6162eac7eb0713f38102d63062239cfc8f31a7a6362c5cec5cd9405f3",
    "lab/portable_gpu/dream_output_trace.py": "a85e9f5d6dec4d71d09317d53c7b20e1c4819fe2481fd97233017ceb7c5bf25c",
    "lab/portable_gpu/dream_ownership396_memory.py": "d24d83f2fedae8025d8aeff208ef83e14b3ca5af85ac2e28ecaf01d85054119b",
    "lab/portable_gpu/dream_ownership_archive.py": "7cfed9b98891f6e4b90f0b014064506ce5caa98e918301d5262392d166db17ff",
    "lab/portable_gpu/dream_ownership_book.py": "138249439771b862a7f6ae3a0ae9ba316b6691de6ea03e4645bae5941c90ed67",
    "lab/portable_gpu/dream_ownership_cpu.py": "9e729c81bc8867281d42069e57e7947524d90fbd1703a820381dde3a9c38756d",
    "lab/portable_gpu/dream_ownership_ir.py": "bf9fa3c527e8ae960489ffb2c691136c3df40798cbc2d01898ad9911f945e7bb",
    "lab/portable_gpu/dream_ownership_learn.py": "48d86768a9b061cd1aaf6c608a91e2671eb00f109bd72bdb84f6f8687190fa8a",
    "lab/portable_gpu/dream_ownership_study.py": "7afccdaa6bc76076c211bbcc4826eccd653dbd49375ab7a68af1a3c33ee9cbec",
    "lab/portable_gpu/dream_ownership_verify.py": "38bb85e070c5452e23a8ab45d7aaff12120ddf27cf159f49814bb2e77ee22a07",
    "lab/portable_gpu/dream_ownership_work.py": "67ac83d7faf2cded27494e707ecfc1d560779bb5f35ca5a426a999980b5dcc3c",
    "lab/portable_gpu/dream_ownership_worker.py": "9a1d03fabca230baf708f928319b32cad9fd290168c9f80de6aa652f16c2d2ef",
    "lab/portable_gpu/dream_packed308.py": "123c3778a165a44dec7b757ebce8f6ed97b63eae06c88d66719e37ed30859198",
    "lab/portable_gpu/dream_packet214_worker.py": "ae24bdaedac5a1ac4ae2b8d5b91b892912990c3f395e63174ba77a9fe1fc3d54",
    "lab/portable_gpu/dream_partition409_memory.py": "207f688264bf3175ce924f2553f2261c4152213739ec4ddfc5237222a38ff0d5",
    "lab/portable_gpu/dream_partition_check.py": "ab122345d150662205c2b72382abeb93320ff69a0b2fbcb79f64f4cfeaf8f2af",
    "lab/portable_gpu/dream_partition_design.py": "52c6aa3d4766db0e757333f17ed4a780ad59c8a2114067359747634565b63667",
    "lab/portable_gpu/dream_partition_effects.py": "d46e24fb2c843a8603568b2e6be806329a7987e399c6dcb8daa66fd2c016e714",
    "lab/portable_gpu/dream_partition_followup.py": "b9b700dee2f993e536cbf275b5f6823cc151f7150cb7e6cded56b2bf158ac5ab",
    "lab/portable_gpu/dream_partition_repair_check.py": "9d6ce559d296887a36dc089da061f556ef13935d47882ad5fc5ac0801baf494d",
    "lab/portable_gpu/dream_partition_repair_study.py": "47594f31c1eb5c1bb314e1cdbd0b7ab161dd89eae34a501bca4189605cfa7f57",
    "lab/portable_gpu/dream_partition_repair_worker.py": "201290d70e5db5ae9489465d7e044c981718e9aafce3d782fbcb6d90b177a897",
    "lab/portable_gpu/dream_partition_worker.py": "0a62061ed9b6c3bda5b39656338a6488801bc653cd3a1e99046f6006e10a2997",
    "lab/portable_gpu/dream_pipeline440.py": "6ed7f66ea860aaa98274d5224249c3b672807c190b88de80a15070615c025ca0",
    "lab/portable_gpu/dream_pipeline440_build.py": "940145b621b505c775da859119325c907769508811dcc35b4dcf81be850e6a13",
    "lab/portable_gpu/dream_pipeline441.cpp": "561e2bc0139f634cf8c3e25a1c3d20104726c6e8064dc0bb83531ee357218855",
    "lab/portable_gpu/dream_pipeline441.py": "1cd6c4b40cd0590f6d7c426fcba1e5490ccc6194fa566f818bfd75b55ef8f34a",
    "lab/portable_gpu/dream_pipeline442_correction.py": "2520b299b917203449e5bf9d51e743f34e7cdb514f4c821427ecf69d6cec3f86",
    "lab/portable_gpu/dream_pipeline442_receipts.py": "b0e4b4e286ca6c3034bab0216314c6a036118e5a80c8cb970cbfd8cec090d6d6",
    "lab/portable_gpu/dream_pipeline443.py": "f2ff9c769307dfb95d9a9d7978bca283a7337efdb7c9f9f5af00f03a7faf1046",
    "lab/portable_gpu/dream_pipeline444.py": "b93ecf359ca8ca07557fc4f16e5de765545aa0b51c85124f86350d9e9e51edb7",
    "lab/portable_gpu/dream_pipeline444_audit.py": "7f70f6fb27c46f4e7aa34bc09b3fa67cabb588cd45c234be474cab6b1b18722e",
    "lab/portable_gpu/dream_pipeline444_launch.cu": "e18a6c70dacc77f480e58b0869824783e77bfb8d14c399177dc0deb125452d28",
    "lab/portable_gpu/dream_pipeline444_recorder.cpp": "64fd92f1eef7045244a387913758e0b04b2b165344715163fcd709f1b770c13f",
    "lab/portable_gpu/dream_pipeline445.cpp": "fb258dd4ed60e937f1f9cafa6817d78bf537a4610793c30a236e799101e14916",
    "lab/portable_gpu/dream_pipeline445_audit.py": "20956da1459c00269cab30169e67f6a7c735032cd0a00ae293fd47e29dc60717",
    "lab/portable_gpu/dream_pipeline445_ir.py": "c9054c799fee307d2d6a783b9debcbdfb3bb36864a1f40e4577728fedde5eeb0",
    "lab/portable_gpu/dream_pipeline445_results.py": "485a41cf15f1ee0213882468135261384e5b687a57ab79f582dd5c052cf2abcb",
    "lab/portable_gpu/dream_pipeline446.cpp": "b1ab5de60c47ce52113cf57176ff999218c8be7d67ad4dc6de481607bba33fb5",
    "lab/portable_gpu/dream_pipeline446_activity.py": "af964ef7f57db17a51668e82ef674f81df3d3724e5f127282eda198e287136ae",
    "lab/portable_gpu/dream_pipeline446_audit.py": "8afb9c6c6b7b00691c889360d7a311c680198e53e3dfddf2a2435a3230dd6340",
    "lab/portable_gpu/dream_pipeline446_faults.py": "80b3f5f6e2c07fb74437780885de48cff04163f7e7bf50cea521350eaf044aea",
    "lab/portable_gpu/dream_pipeline446_ir.py": "3e6cd9473f51b69d5518beb161ed19236d6144652fe685c5bda1ed811f4d07fb",
    "lab/portable_gpu/dream_pipeline446_repeat.py": "9f42f08f6ce882eb5844ca97290264c2ff3dfc9270f47bdeae374ef4d1a5d8da",
    "lab/portable_gpu/dream_pipeline447_audit.py": "45e432f29555139a7b856d9823be6ad40a7a631d5fdfe5538fb4c890ad59dddf",
    "lab/portable_gpu/dream_pipeline447_finish.py": "087539cfd9d9c4f5478c52507eaeab222ebf774653e4962c2d00f0d980f2be41",
    "lab/portable_gpu/dream_pipeline447_fold.py": "397929cf7fba978593a12509c40a314b73f0682b1da73e9d0ec1188498c6e1b4",
    "lab/portable_gpu/dream_pipeline447_operands.py": "83dfef2f6f3a7a44ed48f0ab9d70d2d1c62c9e8dc3a0b4cbcbfbc56496bde4f9",
    "lab/portable_gpu/dream_pipeline447_probes.py": "081ff631498485883a786f056d12938a1a1938e323a4c30fcc16a983fde84c3d",
    "lab/portable_gpu/dream_pipeline447_stores.py": "0c480f2e8354fd40a6900b607ef8845b3c1e34857c32555bcef5a953b19e88c3",
    "lab/portable_gpu/dream_pipeline448_decision.py": "6da4dece06b1c241acda317705f33805b65c4df920404091eb18d0c831ee6572",
    "lab/portable_gpu/dream_pipeline448_memory.py": "85a976a4d76283f542fec2748d499806468ef807f1ef0b2c0e871658089b8bf3",
    "lab/portable_gpu/dream_pipeline448_probes.py": "6392ac0284c447db22b076ddc4ea25cac857f4d71d49731eb57b3b71a37efacf",
    "lab/portable_gpu/dream_pipeline448_study.py": "285297e69908d28820c2f68e29f8c2414fa8f5a6cd6b5df5b4182faf4bf63d82",
    "lab/portable_gpu/dream_prefill_build.py": "c1061074394b1b51d8ba1d5b7572010b190e26848167c5efe927ebc1aab3d11e",
    "lab/portable_gpu/dream_prompt_path.py": "45ba449c455d647595636b7acb19f9f3bcf3bdd83eb7e0aeaada79ac8455d851",
    "lab/portable_gpu/dream_reap115.py": "4744903939918a0414335b27bca7c62046eb0f89177a1f4c1d57c4bf1f8a0f2a",
    "lab/portable_gpu/dream_recall.py": "875f9975bc5f9ec08bc7b5c58beb8353dc7ee385fa96cf7c86d5317e08685a62",
    "lab/portable_gpu/dream_route_trace.py": "72e05decc13261e03000be11e2c6bb56e50fd792cf3e40bd8c54174da55f9c67",
    "lab/portable_gpu/dream_router_audit.py": "bb836245d0bf8401fb22af71327b83b78ea1a2d36582ed68441aa4e643f7d7d6",
    "lab/portable_gpu/dream_router_build.py": "518a3b608da9a7c7b30fe0781e5d9d5948ac98a24be42dad30e4233b671d7d5c",
    "lab/portable_gpu/dream_router_panel.py": "b371411afea31bdbb4995b6352d3ff689999acd6d28a2ba1b7878b2503bd20cd",
    "lab/portable_gpu/dream_router_probe.cpp": "29255e4f8fb5308cafd85a88cf217720396936a220a23a0b0189ac42fcdac6da",
    "lab/portable_gpu/dream_router_trace.py": "3480c8b97e38537c0946473f4857d5aa6578c7b02908f14594b6d8aca815d7d9",
    "lab/portable_gpu/dream_router_worker.py": "da720d48ac2cc282dd69fb28bda1e4cbcfea8bbcbc9fd5d9ee4071ad0dc7878d",
    "lab/portable_gpu/dream_sequence_audit.py": "9d02d6acd2a58fd92d830647e526a3c2e7bdb49af52b0b3e351dee6fc607a8b9",
    "lab/portable_gpu/dream_sequence_build.py": "6d51b5558aaa99054d4bff6e46ebade00e58df0e64bfe2c76f941605309e9509",
    "lab/portable_gpu/dream_sequence_probe.cpp": "c43e8325117c54e1095a27e9656ee641f3dcec1ea9f6a7672574d9ae78a5d916",
    "lab/portable_gpu/dream_sequence_trace.py": "c6af10cf0fa5d745e4297b22c64193688f511b7d6a59dfdaef3e9305ddea2328",
    "lab/portable_gpu/dream_serving330.py": "44fb9b71615c1851a500fb79cfb43a71921551553b3af4de0c09410644f1255e",
    "lab/portable_gpu/dream_serving330_worker.py": "6292a95d21ab32cd8440c63b45e16e09ac9827864d61c1d0d10e26ca94c0711d",
    "lab/portable_gpu/dream_serving331.py": "cbce5fa7b705851861a1fce7ce98219bb0fe81cbb49531c453ef3e08933fef9b",
    "lab/portable_gpu/dream_serving331_check.py": "3f259d2c9017c90a483b1a9143c38f0b1d168d459828d280801499b852abc3c8",
    "lab/portable_gpu/dream_serving332.py": "30adf59d8faaea66219fac8113f79fd5287d5184a5da382093db459a4a003a4a",
    "lab/portable_gpu/dream_serving335_memory.py": "b8cd3215cbb8b09a6a037ab6ce87bc1ce4beb109cfc4e5e0a8812e005f7d8e08",
    "lab/portable_gpu/dream_slab366_memory.py": "70b9438ae5a2c269dae7ba6d6cb01beb2e56ada7d0dbaa981727180c9b7a2411",
    "lab/portable_gpu/dream_slab_archive.py": "e47f0db7861f77b23772128fab9ad4c0b49bfd81a5ec7dd74d22a3b406a0ba1c",
    "lab/portable_gpu/dream_slab_cost.py": "30e4e698ad89cea5815ccce66ee485e20717b627e008160a5c88951e54469406",
    "lab/portable_gpu/dream_slab_cpu.py": "4faa73a8157cf70a95c12edb3667b9194d58f0c0d01648f7f867f5a662423949",
    "lab/portable_gpu/dream_slab_curve.py": "f13a884e7406d3d8a1d0eb4e60d5aaa9c49da5e90143e67cb6c52cf79e22410b",
    "lab/portable_gpu/dream_slab_ir.py": "0712003dedc4655f4eeee9c763ef25f54b3f2b1c65849c0037670dce616aada9",
    "lab/portable_gpu/dream_slab_learn.py": "83a40bde724d24ec9b08263ffe8a12b934a7776af208951b8c5a0108dda34199",
    "lab/portable_gpu/dream_slab_study.py": "26643a3c0accf24921de882197d96c4cd524e05297868296b335abe26673ad5f",
    "lab/portable_gpu/dream_slab_verify.py": "d56997261602bb094f8020f254d76175977ee64c71b37bee105614beb442bfc3",
    "lab/portable_gpu/dream_slab_worker.py": "82ada546b9e3244081056cad877fdcbb2d091ffab58ec98ae451a8d081eca109",
    "lab/portable_gpu/dream_spans315.py": "5df022401023150f31e51c119a1e929bba37eedf847207cb3e11ff3b1289be38",
    "lab/portable_gpu/dream_sparse_archive.py": "cd4c6f331ec310dc3f198345072161bd1bb9955aa939f9fe05fa74e20ba2e4d1",
    "lab/portable_gpu/dream_sparse_cpu.py": "77fce6c8af9bc2cae59e32dd6fb22a34a5eba1a771c8899b595bf5ca8355a669",
    "lab/portable_gpu/dream_sparse_diagnose.py": "6a14f30237c3c647a3ff7a20c97b7a53ac688ee5addecfbda92cb9ded9576a9a",
    "lab/portable_gpu/dream_sparse_fault.py": "e26e3708ac10bbc310c5ca750e058ac4241d4c5e4bbce608dfc526ca659c740d",
    "lab/portable_gpu/dream_sparse_ir.py": "f7142a7732320d87a8cdb4003156ac964a56fc5805fc9bceb8c562ecf099b24d",
    "lab/portable_gpu/dream_sparse_learning.py": "8419681feee7dd42ea577e916815c4c1217666cdfafea5dbe453678f351c953e",
    "lab/portable_gpu/dream_sparse_origin.py": "c6d0ed000e9a88054068e5145e0419aa31a29103c863f302c1f185ccb3aecf05",
    "lab/portable_gpu/dream_sparse_ready.py": "f81268f32c8912106005807cc302e8d5820c34ef25854208b57214f1bd9cace7",
    "lab/portable_gpu/dream_sparse_study.py": "1a82cab1f7888565c61f8201231c3f588e4e87e01a3e29e6e68d5e83b5434c1b",
    "lab/portable_gpu/dream_sparse_tail.py": "e7ea2c3006b4254e2a1c09519521e6064236edeeccc5d188742f43940538c17a",
    "lab/portable_gpu/dream_sparse_valid.py": "f26956819b35c67c4f0dfdd1c87c9108de3838044edc6a6dc4e1c4c99034179b",
    "lab/portable_gpu/dream_sparse_verify.py": "84219d9504cba6ef1065c1b865643d778c9ffd4894b41a0495efbfa4719882be",
    "lab/portable_gpu/dream_sparse_worker.py": "a513e8351759e749e24c25bfe96a8d9e866d9db153d02919793dbf0fb16dbb7e",
    "lab/portable_gpu/dream_tail262.py": "998324ba83999a37b4457ecb3059046ed97518f59e6e598061d380fa19f287a7",
    "lab/portable_gpu/dream_vocab376_memory.py": "afcb3c083635e42caf1dae0415335564fd708c1144e4825c8ca2a4599fa74e03",
    "lab/portable_gpu/dream_vocab_archive.py": "0aec57b58d9d2814086eec2d4c47baeffa62767960eb8e00ab011513c6cb0cc0",
    "lab/portable_gpu/dream_vocab_book.py": "f1cdcc9743e4fb73bc90e6bfafe1fa4478938c0137adc22ef786daf93016b357",
    "lab/portable_gpu/dream_vocab_contrasts.py": "bb9ee83d1c74dd852fb8666b123f0f9d02559c5ed07c31646e071509f9670df1",
    "lab/portable_gpu/dream_vocab_cpu.py": "0598cafe3f6e153bc1342421f06ed000ed0f57b6705dffe69a53c6053de5d7a7",
    "lab/portable_gpu/dream_vocab_ir.py": "7f43b7884da891cbc082a10190ac38dab82b2f796a752e8781fc5fbd7144a6c4",
    "lab/portable_gpu/dream_vocab_learn.py": "215b4d2ccc04670d76957b744d1cd5488d4832afb8d60f3fe6ac984b15a7adc9",
    "lab/portable_gpu/dream_vocab_plan.py": "2f610450c03d961aa2367ed20938303794d81bb726469be41f8f5dadc0b46c9f",
    "lab/portable_gpu/dream_vocab_risk.py": "421fa23014186b2f596080feaa70b69332eb375622f2c521ef0a6fcc34ad0c00",
    "lab/portable_gpu/dream_vocab_study.py": "8bd688fb5c181f0a228da54349684b2c26cbdaf217f9c0ff3b921dd3132b9969",
    "lab/portable_gpu/dream_vocab_verify.py": "5f7499d969da2a25ee8e2aa66e36dad65a7fdbc71745e9a32c96fa170e15d306",
    "lab/portable_gpu/dream_vocab_worker.py": "21d20bdbd64d39b06847f81d1f7713963039e5ca681d5bf67a952a1ede7c1517",
    "lab/portable_gpu/dream_warp432.py": "d2a49386371cd45dc402d33c743a9b1b34018a4d9d36682e87aae32b6483e692",
    "lab/portable_gpu/dream_warp433.py": "06854798abf2ae9a35e6e89008a3849498bc27587f8137a32c1097033ea03ba8",
    "lab/portable_gpu/dream_warp433_build.py": "315dd18dc81210a3fd4e147b27df944a676b77bf05207d84c178309ff162ecdf",
    "lab/portable_gpu/dream_warp434.py": "9167a5418e883c92429b68e6ffd5baf9eb6058e57e9e4d44dd93290b4e985628",
    "lab/portable_gpu/dream_warp435_addresses.py": "02e5a15b679e7bb24bf0302c5807f8a5e9b0b0f6c3f0bdfdaa289476d9b3e3de",
    "lab/portable_gpu/dream_warp435_channels.py": "e48aaa1cf795321dff86c8ae27e67033deb37bbdc8f56389a564f2f9484b0310",
    "lab/portable_gpu/dream_warp435_fold.py": "5d640c4845c2e2d352640d046a1eb84eac9c70a051b8f19d87362f637b02e4d7",
    "lab/portable_gpu/dream_warp435_origins.py": "1572886b5d80da8e754cd4211afadc0a06b17c431bcf6ee06d7367e29b300e4c",
    "lab/portable_gpu/dream_warp435_receipts.py": "fc0de8d2ecf48cf730ac8d6d4b6ef01c427050423cd5235bf2bf51bf894cc7ae",
    "lab/portable_gpu/dream_warp436_audit.py": "b3f676cd0b07053cf7bdc4b53cdc4e08dc1925be3ead3de0c5dc2255c885f46d",
    "lab/portable_gpu/dream_warp436_delivery.py": "fdbeb8b99a6326b06500784f8824586051043358cf1a5399c63104dbed2507a4",
    "lab/portable_gpu/dream_warp436_study.py": "5eca15dcabbb51e91e9c6e5f6e582317d95afdfc16542c77977d6030fbe0e8de",
    "lab/portable_gpu/dream_warp437_faults.py": "c15ddf74415d6604ec07bda3a69508aa69f741606d91f9d285589c2b0bff8fac",
    "lab/portable_gpu/dream_warp437_scope.py": "00cb2278075365dcda285471ac72c1cb1d649e52cb53b42eb838e363e0c57eba",
    "lab/portable_gpu/dream_warp438_decision.py": "acebe5d0b1a261ccb2edabfb983271c978d71a9f4a0afaca9e2281b50258bb10",
    "lab/portable_gpu/dream_warp439_memory.py": "eaabdb7f8f7253149a1c9621a24343d9f89dd3d11e89de3f0994d6223b44c095",
    "lab/portable_gpu/dream_worker_cost.py": "7d326c8868d1988c7e4f474a617ce530af76711dba9bae7a7c175e19307722e4",
    "tests/engine/test_arrival_forecast.py": "35bd5fdc01ed93b26d21727efd10194650f56712f584a6df607e4e5c2df7007f",
    "tests/engine/test_arrival_plan.py": "d104afbea95d304a768e3aa6be7834c59d50ed9a55ae087d73ef8148a7e07dac",
    "tests/engine/test_dream_ancestors333.py": "c826cdd4d924a5ac4fe777fe93adafe62bfbcbc78ff2ea6cc9199752fa2e55a0",
    "tests/engine/test_dream_census337.py": "950e42a1da869617652ae0e3c7005237ea3c70563811ff13e5488f416d7e4cfe",
    "tests/engine/test_dream_colpair.py": "43e7ff6478f4a4bb6d434592529234773b4e5d0e40b64f38c4f92a9828b2d5d7",
    "tests/engine/test_dream_colpair_book.py": "1327e4e2bc23bc7fc3901e5a2fa705d360562a7af3b3a6e1ea04230fdd2dc990",
    "tests/engine/test_dream_colpair_work.py": "4c53cea32c11918072453f6dc7110caf8369a4ab18f815fed755364e50e9cc2a",
    "tests/engine/test_dream_dense_bound.py": "8401b9e6b369e1a2935e26f276ce17e797fb133ce8d089fda9bfab4c19d81b46",
    "tests/engine/test_dream_dense_live.py": "c41bf49e414034a30f3f98ba529529da2df64c1c4f8f882d93a949b6df341c4d",
    "tests/engine/test_dream_dense_williams.py": "c0128fed098d3f2b2ab28f5075a66c163b4a00ddf165aa03010b9345b272674c",
    "tests/engine/test_dream_equal425.py": "6b38924e16ad7bad2a632d12036b070adb8440aad2477099965898dd51a286ac",
    "tests/engine/test_dream_equal429.py": "174cebf718914f5b2a58ded643d8aa52e415278747e3baa69e57f648aa86ab94",
    "tests/engine/test_dream_historical.py": "1e75726e842f5e62aee9a355aa0da5a491912405e8b914c48960b6f1f9066d4d",
    "tests/engine/test_dream_joint_cpu.py": "d9dcb3a22a0bc0bacfac3cb6cc82b237705d61450833ac234f62bbd0258777ef",
    "tests/engine/test_dream_joint_floor.py": "fdc77f8ab899687ca0ca81cdb454ad8772932c5903c21b126b21be1bcc34a550",
    "tests/engine/test_dream_joint_tail_risk.py": "76ed583fc1105603590f43d651416543197216e255af124ae73fb91948e3f14e",
    "tests/engine/test_dream_matrix421.py": "fd99e43548ad7126068ae96bc3d47b601e4190687c1ec0335b30105206290b64",
    "tests/engine/test_dream_offset.py": "3d478fc7530e51db815232378af61f29a30ec56e6f9008d5355e04688819fd51",
    "tests/engine/test_dream_offset_study.py": "d9fd43edab4770ecd3cfb5be2d2c0c1e69130618a5f723c0d8b79a34f1155ec3",
    "tests/engine/test_dream_ownership.py": "95edccb99e50b494045c2b1efa359eef39bd14ce0ef90bba2921b332d7996497",
    "tests/engine/test_dream_ownership_book.py": "23e28c7ffb79523db010a07657f692301e7d7c1d38c6e6bc11d43fc015532293",
    "tests/engine/test_dream_ownership_work.py": "e81d3bccbfd199af7c398461209fbc5d938e95688f5de5c12ed21479e9b7963e",
    "tests/engine/test_dream_prompt_path.py": "9fd5242d99b3a5153427ddbb0fe234cb1e24c3e0d7f24fa429fa7a22469dc8f0",
    "tests/engine/test_dream_serving331.py": "9234d91053dc13a456dd8903ef201f4f21d03829f90534bdee4425155f469555",
    "tests/engine/test_dream_slab.py": "7a8b2462c69bd9e0e01c145887c8a4ff66ab4e2e4cfb43c52178e4b60d806fe3",
    "tests/engine/test_dream_slab_curve.py": "a4ff91deb3ca8f67096334eb01d2479ad73284ef57144ddfb093b0db6d1b9f6d",
    "tests/engine/test_dream_sparse.py": "78fb47d576c509125be782c22f3a45ae7a3d9947f72b3d1de36ae1d3eac688d0",
    "tests/engine/test_dream_sparse_learning.py": "f37be12d4453a74311bc846d825ece9f035dc3823be1c73b05321897a02bb978",
    "tests/engine/test_dream_sparse_pressure.py": "4ca7f5d779c3530cac1483246e737b331bb6b93df76064a22e060fcfe3fd1be6",
    "tests/engine/test_dream_vocab_contrasts.py": "ce95a5513c7c004af20445578d487590879d4cbee6697788aac005af48301fbe",
    "tests/engine/test_dream_vocab_ir.py": "73b4aa35a307e39ad25260d17d0a8f1671bba2fec731f2ab7ee507aa6cf0568d",
    "tests/engine/test_dream_vocab_learn.py": "a8c7df0c3e0ccaa8d198ebb49eb0da94d19c1c1a377c7585db5ed5ab8ec62541",
    "tests/engine/test_dream_vocab_verify.py": "c939c1a86eaa80b922d92f110db93bde59d0d12973fe87de4d0033b5f97a1d20",
    "tests/engine/test_dream_worker_cost.py": "2843ef6f61c73314721356a75b9efd64c5e525062d91949392db098e446378fa",
    "tests/engine/test_engine_deadlines.py": "65c731471502c4673dff7e926e9ebcebb02a96715e8185ec9b4655c5989a9c62",
    "tests/engine/test_matrix_experiment.py": "88f1dec26d9953ef6615b70d0cc745e0c6848a19877b2f65cff71c16abc73ab8",
    "tests/engine/test_partition_effects.py": "465275a45c71d051029bfd6f22de8ec3e6f4803c2c1762d0b6342d53675ac99f",
    "tests/engine/test_partition_probe.py": "21757de4c0322f7893a045a9581f5ac54144792464a7dc94aeacee4624b77ea2",
    "tests/engine/test_partition_reduction.py": "e3148bd719b9065aa9b410ccf292c31fa25416bc92aefa98efd016df62184015",
    "tests/engine/test_partition_repair.py": "983a0a8047bb7f9efcc016db76007b6779bb2ac617e6add623d2ceb002b07741",
    "tests/engine/test_pipeline_dispatch.py": "ebb5bf0276ab89140ef07f6d55eb8171ba51cb75a196fdce9857e0e137c8cb3e",
    "tests/engine/test_pipeline_tradeoff.py": "599c0512bf5784000e675d1e7d21a73e2a3321b218ff0b33a269b8bb7612ad52",
    "tests/engine/test_row_reuse.py": "8782d1005b3837f07ca4487ae7d2d233e25774a5f8dc1c6ea9ceec566cb2d11d",
    "tests/engine/test_row_rewrite.py": "f814391c567303bfece929237001ef8f89e3b6bb6e19b00b7e304bbe69c618ae",
    "tests/engine/test_tile_flow.py": "0b411a1aac2f028638a94ba85136320be0611a065259803c0e789ca4f4fa6045",
    "tests/engine/test_tile_pipeline.py": "07f5b226176c866eada1329d26023e7c56611672cd8b97fffb697de8e8924b8f",
    "tests/engine/test_trial_ablation.py": "b7c6bf9f21c35d2c4a56b1450392e6598ad2e96a3a574915ccdb5a8249a458ec",
    "tests/engine/test_trial_book.py": "fa4bf02d792ab80e4372b20c558aa631cf8fd5afa578fdbf2e1ce99ae4aae438",
    "tests/engine/test_trial_coverage.py": "6e9114756a0b0ef8358f9f084fb91315865094760663068fe999887f3aa8f36f",
    "tests/engine/test_trial_curve.py": "374313de281c6ba6708191dd09c73e5b8713872bb96001033aef68e3a4363bb4",
    "tests/engine/test_trial_history.py": "f8e89cf39733a9b4db25fc48f3244b15993c7eb56fb3a0bf26347cbfbeec592d",
    "tests/engine/test_trial_policy.py": "4d16f4470163e6c4e4fb1d2512ea939181a5bd5c6493db2bcf250841722b0c77",
    "tests/engine/test_trial_repeats.py": "e2c283e328d1ca2abbcb9ef0ddd47d3809c217aac47034ccc5b762c0dcbd7c3b",
    "tests/engine/test_trial_risk.py": "c52e91a2952792a2c0d92d89519e89b0ceada800e423d9e9298211baf8b7d16f",
    "tests/engine/test_trial_tree.py": "5792e25456509dc62bed8cb985f0b484555f0d218f422c5126cd6a72fbcd8d27",
    "tests/engine/test_warp_channels.py": "70f4cd30fb319f6a951e2a00d859113260c9f81e89ca785d77b71ca3018497f0",
    "tests/engine/test_warp_delivery.py": "230ce3862ed5f6d08484d54bad0065fbede587e548b67ad1b9c46d6dc3bf6090",
    "tests/engine/test_warp_exchange.py": "68786c34e6e193b22ef66d6cadd236e4e0a22f8cf8704585015b61648d9e2f1b",
    "tests/engine/test_warp_followup.py": "753c80940971699c7c66c7cd03837db226c58dd3d668ad4fc9fea0ead7b88834",
    "tests/engine/test_warp_interventions.py": "f9e4f6c0810438eee4248fb693a23a3f7d9463765a9ccf9ee9b95153347ab96d",
    "tests/engine/test_window_exposure.py": "7350d049cbbfc036b1484f20ffc940ef9cf24b4b9a2432976219e9f82077ea07",
}
load = prior.load
same = prior.same
TRACEBACKS = (
    "finish443.err",
    "disasm440.err",
    "addresses446.err",
    "negative445.err",
    "build446.err",
)


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def paths(raw):
    """Replace only the public workspace marker in the five Python tracebacks."""
    data = raw.copy()
    for name in TRACEBACKS:
        key = name + ".relative"
        d = data.pop(key)
        need(b"$WORKSPACE/" in d and name not in data, "changed traceback")
        data[name] = d.replace(b"$WORKSPACE/", b"/workspace/")
    return data


def partitions(raw):
    """Rebuild the digest chain of each paired response without private values."""
    docs = semantic.expand(raw)
    old = ptx.expand(raw)
    plan = link.get(old, "launch")
    first = load(raw, "private445")
    second = load(raw, "private446")
    need(
        first["scope"] == sha(old["launch.json"])
        and second["scope"] == sha(docs["launch.json"])
        and first["tool"] == sha(raw["attest445.py"])
        and second["tool"] == sha(raw["attest446.py"])
        and not first["raw_values_included"]
        and not second["raw_values_included"]
        and second["before"] == sha(raw["private445.json"]),
        "unbound private checks",
    )
    old_items = {}
    pairs = {}
    for k in proof.ARMS:
        n = proof.si.ir.gen.path(k).local.width
        for i, (a, b, expected) in enumerate(plan["oracle"][str(n)]["parts"]):
            before = f"part{k}a{i}"
            after = f"m{k}a{i}"
            t = link.get(old, "step-" + before)
            u = link.get(docs, "step-" + after)
            need(
                t["sha"] == t["step"]["stdout"]
                and u["sha"] == u["step"]["stdout"]
                and u["observed"] == u["oracle"] == expected
                and 0 <= a < b,
                "unverified store response",
            )
            old_items[before] = [a, b, expected, t["sha"]]
            pairs[after] = [a, b, expected, t["sha"], u["sha"]]
    same(first["complete"], old_items)
    same(second["complete"], pairs)
    need(len(pairs) == 56, "lost partition")
    return len(pairs)


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    for k in ("account422.json", "exposure437.json", "next438.json"):
        same(sha(raw[k]), prior.PINS[k])
    account = load(raw, "account422")
    same(
        [account["launch"], account["release_cents"], account["observed_only"]],
        [False, 0, True],
    )
    pieces = paths(raw)
    built = link.replay(pieces)
    same(built, load(raw, "attest442"))
    routes = dispatch.replay(pieces, built)
    same(routes, load(raw, "attest444"))
    virtual = ptx.replay(pieces)
    same(virtual, load(raw, "attest445"))
    # V447's replay also reruns all V446 checks before accepting a trace.
    ordered = proof.replay(pieces)
    same(ordered, load(raw, "attest447"))
    actual = load(raw, "attest446")
    partition_count = partitions(pieces)
    summary = study.review(pieces)
    same(summary, load(raw, "attest448"))
    counters = pressure.attack(pieces)
    same(counters, load(raw, "counter448"))
    advice = choose.explain(pieces)
    same(advice, load(raw, "learning448"))
    need(
        built["supervision"]["workers"] == 143
        and len(built["images"]) == 14
        and built["projections"]["checked_projections"] == 14
        and not built["device_execution"]
        and routes["cases"] == 10010
        and not routes["gpu_execution"]
        and actual["known_failures"] == ["j8p2", "j8x2"]
        and not actual["g2"]
        and virtual["supervision"]["workers"] == 70
        and actual["supervision"]["workers"] == 94
        and sum(v["checked"] for v in actual["programs"].values()) == 7776256
        and summary["unique_bodies"] == 12
        and counters["operand_rejections"] == 48,
        "changed controls or counts",
    )
    return (
        parent,
        built,
        routes,
        virtual,
        actual,
        ordered,
        partition_count,
        summary,
        counters,
        advice,
    )


def diagnose(results):
    parent, jobs, routes, virtual, actual, ordered, parts, summary, counters, advice = (
        results
    )
    simulation = jobs["projections"]
    original = parent["report"]
    outcome = advice["decision"]
    return {
        "identity": sha(encode(INPUTS)),
        "prior": PARENT,
        "trial": PINS[TRIAL],
        "metric_deltas": PINS[TRIAL],
        "level": "verified_offline_program_interventions_and_correlated_host_checks",
        "advisory_only": True,
        "measurement_qualified": False,
        "max_proposals": 0,
        "next": "pause",
        "isolated_only": True,
        "device_execution": False,
        "training_labels": 0,
        "production_training_labels": 0,
        "cause_confirmed": False,
        "usd": 0,
        "report": {
            "identity": original["identity"],
            "hardware": original["hardware"],
            "engine": original["engine"],
            "target": "SM86_Q4_K_up_gate_J8_J16",
            "identity_scope": "historical_CPU_identity_without_device_transfer",
            "parent_kernel": original["future_input"],
            "paired_55": original["paired_55"],
            "exposure": original["exposure"],
            "combined": original["combined"],
            "attempt": jobs["rejected_model"],
            "host_projections": simulation["checked_projections"],
            "built": len(jobs["images"]),
            "unique_code": summary["unique_bodies"],
            "simulation_only": True,
            "supervision": jobs["supervision"],
            "technical": [jobs["collector_interruption"], jobs["reader_interruption"]],
            "setup_failures": routes["fixture_setup_failures"],
            "dispatch_cases": routes["cases"],
            "specialized": routes["specialized"],
            "fallback": routes["fallback"],
            "dispatch_monitored": routes["monitored_successes"],
            "dispatch_known_ns": routes["known_worker_ns"],
            "ptx": virtual["supervision"],
            "physical_model": actual["supervision"],
            "simulated_comparisons_per_layer": sum(
                v["checked"] for v in actual["programs"].values()
            ),
            "independent_replications": 0,
            "paired_partitions": parts,
            "symbolic_outputs": ordered["store_routes"],
            "activation_math": False,
            "negative_probes": {
                "host_ptx": virtual["calibration"]["checked"],
                "host_sm86": actual["negative"]["checked"],
                "operands": ordered["operand_rejections"],
                "masks": ordered["mask_rejections"],
                "prefix_or_copy": counters["operand_rejections"],
            },
            "contrasts": len(summary["contrasts"]),
            "interactions": len(summary["interactions"]),
            "counters_checked": summary["predictions_checked"],
            "vetoes": actual["known_failures"],
            "missed": summary["prediction_errors"],
            "observed": {k: x["measurements"] for k, x in summary["images"].items()},
            "static_only": outcome,
            "error_feedback": advice["error_feedback"],
            "elapsed_device_ns": None,
            "ttft": None,
            "end_to_end_gain": None,
            "cost_check": PINS["account422.json"],
            "new_gpu_actions": 0,
            "forecast_uses_runtime": False,
        },
        "episodes": [
            {
                "question": "was_the_reference_correctly_projected",
                "evidence": PINS["attest442.json"],
                "intervention": "fix_host_bank_order_only",
            },
            {
                "question": "which_loads_cross_the_dispatch_guard",
                "evidence": PINS["attest444.json"],
                "device_answer": None,
            },
            {
                "question": "were_operands_preserved",
                "evidence": [PINS[f"attest{k}.json"] for k in (445, 446, 447)],
                "status": "correlated_finite_models",
            },
            {
                "question": "where_are_extra_reads_generated",
                "evidence": PINS[TRIAL],
                "intervention": "fixed_shape_and_copy_variants",
                "runtime_cause": None,
            },
            {
                "question": "is_duplicate_work_worth_repeating",
                "evidence": PINS["learning448.json"],
                "answer": "pause",
            },
        ],
        "avoid": [
            "rewarding_compilation",
            "using_simulator_time_as_speed",
            "merging_counter_failures_into_passes",
            "counting_duplicate_bodies_as_separate_discoveries",
            "ignoring_inactive_columns",
            "cross_hardware_admission",
        ],
        "unresolved": list(
            dict.fromkeys(
                [
                    *parent["unresolved"],
                    "register_lifetime_cost",
                    "real_copy_overlap",
                    "mufu_device_semantics",
                    "controller_and_service_qualification",
                ]
            )
        ),
        "required": "investigate_the_measured_native_residual_before_further_static_work",
        **p.plan.DENY,
    }


def remember(store, folder, *, checkpoint, lesson):
    return paired.remember(
        sys.modules[__name__], store, folder, checkpoint=checkpoint, lesson=lesson
    )
