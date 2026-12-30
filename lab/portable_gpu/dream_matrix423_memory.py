"""Record the two linked matrix interventions as advisory evidence only."""

import sys

from ironmule._experience_store import encode, sha

from . import dream_group_record as paired
from . import dream_matrix421_study as research
from . import dream_offline_record as journal
from . import dream_partition409_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "f7be909245ff291b8b14c5d61fb8551778f0a0524926bb7ad93b54ade31d4573"
NAME = "matrix423"
FROM = "partition409"
PREDECESSOR = "lesson409.json"
PRIOR_TRIAL = "attest408.json"
TRIAL = "attest421.json"
MODULES = (
    "matrix423_memory",
    "matrix421_study",
    "matrix420_receipts",
    "matrix420",
    "matrix417",
    "matrix418",
    "matrix419",
    "group_record",
    "recall",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "accept413.py": "4a8a4fd6a41b4f103e792068905be0172ba3f2e99df12899c039fa72994aee69",
    "accepted413.json": "775983cd98c56001e4fd1a86c70e43ddfe8fe980028f90d478df628a5eaedb37",
    "account384.json": "fe5cc8e868336a747c18b6f55c35cd266a31342d5fe17727ffa4320e97cc0758",
    "account422.json": "4f019df3e6c64aa6c452eaebdf5f247e89bc78bef56cc025de43cc32035a96aa",
    "alter421.py": "42cfa4b73dbb6ae3f34d343ce10e88bfc67292bb129d2700959326d8dde80152",
    "archive420.py": "d76b8871e93fa56000b1b8420db98aa66f2731d32d929fecf6ad62b15d3e7499",
    "asm-l.json": "d387c15a2fa1641245f9c7e0ca5b2ed738cf27e5853711905aa72e1dc6ae3490",
    "asm-lx.json": "49388fc2e66d274e3a4dc83fca9ee51bea664ff16eb5f7f1a3130dcc1e930582",
    "asm-lxb.json": "cede5b97ad968e0ab513411dd27ec562963bfe763b4f793c8a600e4908b9388a",
    "asm-lxm.json": "3f6b6cf8986bf639f364532230c889ba4d97e3190016299a8db09980a2b61dfe",
    "asm-lxmb.json": "77ea92369c9b19bd18f3fdc6d855df005c5cea70f26a27a1520eedf273f00acd",
    "asm-lxy.json": "f50cc798f52b50ba75a4e43562e35b58625629b927a4b288cbce702290ebcb9b",
    "asm-ly.json": "6c04b6bf11ab717172c4f8f2ec9c0bf4b819be13eb581e8b73a322f5490d8119",
    "asm-x.json": "77b46b2e2c3636a4502de8cc4593345bfa9e7aa1b40296a1e97bd836ee4ced5d",
    "asm-xb.json": "01720cd14f0940acc545481edebda1e407045b82f6e5292fb87020df0564ac4b",
    "asm-xm.json": "ce25d69d34dca6c147129d423fb2384f951e2d8632ead098153c1f6612140838",
    "asm-xmb.json": "21ae115d7fea5b483219b56b8ed5cd45a77395e61b0044dd3c204e5d745c4067",
    "asm-xy.json": "7ca2ff336c8b5920e4da013ad64a2daebee5ecf93354af8a19bf68312a69f381",
    "asm-y.json": "7a3acda9760c3f1dfe03a191b945796d7fd107872ebad1ef028e560ba7b3b5cd",
    "assembly415.z": "6a5fc5395a96c6a0553eaaac8670a01d267ba3a2fa4d2483681770404cd65527",
    "assembly419b.z": "b725ca2f52b2ee6fccde47dcde33b00a78d3e64bd406f28b2783a61edbf388cf",
    "attest421.json": "78dce65bea1116f6be4c929157f8a365d47c07399f60331f35ffa99903948293",
    "begin293.json": "1b790cddeee6121082c8b6143602c2395d82bd3d0138cc301406043f5de2e082",
    "begin295.json": "c7efa2096dcebbc002a534d7c01db1b6d5eab1e9817b65225edd5ef764e11302",
    "begin411.json": "5ead59e5f5074c6e7171fad1acca5a9a37244747c8d6bc697d0f9f43a4477a44",
    "begin415.json": "db5e34a0d43469f4766d30ae1a2700d01e90bf2b0238028a8e629e415c2a78d4",
    "begin418.json": "0f757f27826e462e6db1325ef391efd496f3fc5ef5d798a8839d3950070f3fdb",
    "begin419.json": "604a081ebf15653ecefa972cae956f3bc8d735e4316d06717a501adc72e97e58",
    "begin419b.json": "87b2012960e39b3096c3e763aa9771871ccc18e2ee5ae509a280d10e20da11dd",
    "changes421.json": "aad30923ffddaa32ebb162f0adf384bfbd022015e000bb73c6ef9f0e087fe3ea",
    "common.py": "1a9ce3da17303adffaaf0b70f5c2e38c865de4786c5c37ba8532eddcb1debef7",
    "cpp415.z": "5ce9bfd03791a360644c277b191951d2d615bc67ccb2e94ac724fa31356dc6b0",
    "cpp419.z": "a559c218a50b0e1271563f7fbf10ef71110daf35fc54181504d26af161d6d619",
    "cpp419b.z": "a027817c339666cc96198392325f440e9444c2127c972b74a885f5ae3e849e0e",
    "cross0.monitor": "911d67d23c0982bf6036bcf202605008f5d43ad01d5d019115e36583e40a0def",
    "cross0.stderr": "cb535760bc39085462cc25128bd08438926af5b42ab459b38846168960c139f9",
    "disasm412.py": "8c093cd27ac7c6d0a87a3305353ae62bed0d4fb5451f5eb0a78a571f307e6fb8",
    "disasm418.py": "ebf510c1e049ce00360db1b56927fef52c7a92baa8921bff3af4eff581ea8e0d",
    "entry-l.z": "b40866e73ddc826c4d197b7d82893bff6fc7d8d6c46ed2a514f09ba88072e378",
    "entry-lx.z": "4f5030f974f3cf53651012d00c965797b6e351d9deb9ce4133e45336ba0f533c",
    "entry-lxb.z": "a05d4b7d75fd944406225850218a857acb377d3429910d356ceeba2bfd877026",
    "entry-lxm.z": "fb0db8b69e66d405044e97dcd560d9450d31e3d78a5309d975c3338f3ba8ace8",
    "entry-lxmb.z": "4ab6b7ed006d23bcba41f6788b2b973b59cbcfa5247f9fd881a287b92b1d0bec",
    "entry-lxy.z": "a7600a0bfb6792d9ac6c370969ba43bcbb6f8b59150796d21b713001dda4b71a",
    "entry-ly.z": "4c40131fd71e34b07913d992cc668c06486d273313eecc6b2905a41e57c092e9",
    "entry-packed.z": "572382272df23278b69203b6e94569c136be2dfe515692197338a7caacaec39b",
    "entry-wide.z": "419cba5947b4d24ce264ca6c9d3590c735489c8315c513243e09976dd950ce4e",
    "entry-x.z": "a760e2c7f2a1a88805b699b51d6182918d7f517006ec69821b8e5a56c2588a40",
    "entry-xb.z": "6e9cc57c7f819a48fe99ea29445cea30e40cd8247689c3cd1c1c7d3c523ad750",
    "entry-xm.z": "3f5986563adc8af01e3505207991618cb71c54cfdd67d4831ad23e632b47907f",
    "entry-xmb.z": "05ac2dd3556f2df0b18e94e94d0aa4817300fe47a1b64cadb42cd5432f73b559",
    "entry-xy.z": "7a14d22a9c85da416009834b33e77954430a3d9a378a039d9ece7787c052e43e",
    "entry-y.z": "546b28d37c049ed02470941cbce5b3981453ff0da5f69e85524bf3c77a3751f5",
    "expected278.json": "0be7a31da587cee0802c01c41784cf27983e633d9c323ea3061070bc823ab0ad",
    "expected414.json": "dfb34f8690a07029dd29d49be10f94e7d7ceaa0122e386cf85720ad95968b957",
    "failed419.z": "f297c1e3f1fb26185d48d86b3e614942556e3ac8b64e6c6077b416be61b158ec",
    "forge411.py": "720d4b913ac14394474bb7b5fb16c56e1d47d6bdabac711c6523ddd4c91c8991",
    "forge418.py": "e9a31425768bc2572b7b9ed7ff9e44891c4339469f30b65248e81ab21718b8e5",
    "frames413.py": "db12b4eb5fb5d3554b3b7909c24f0af75a39aaeb8498916365230511d90dfe96",
    "gather421.py": "a1286ae99bcc8fc33956f00ab18026fd45463d55a5dca37046d85b6d74b00221",
    "groups413.json": "12a0c584791d673f3fa5d228a5618c47616da9c0703582f988950f9a35a644b5",
    "header415.z": "f4ef129b85fd72ecb9ace2bf257982f6bfa72e5ce7ca5b57097cfba373b9cc07",
    "header419.z": "038878fd6a757f85fb7c9b68a5f81d13e2282dac349471fe70f1e03f55290fb1",
    "header419b.z": "038878fd6a757f85fb7c9b68a5f81d13e2282dac349471fe70f1e03f55290fb1",
    "host415.py": "94a3f774cb9de718fe72817b43851bbeb3229bdd8aadbdae74f61b48594db8e1",
    "host419.py": "f5b474ec41ff60af459e812f8b8174a37f8811bf88c1ca3e5d0a372be9dd8212",
    "host419b.py": "52cc6e6e127cc5103d891f6fec936a000f503802420d1649a667e7f293b317a0",
    "images280.json": "8b343271a88c541ef6da77db07045f5e0e88fa2295321b0467b42592bd5cb23e",
    "images294.json": "162e6589e2011820f6fa4028a39f01ec5d22337746a0d6a53af4d583d2ff77b5",
    "inputs410.py": "9cafa13fe5061e4307aebf6c4f0bc637ca049fc6cc84dfa3d6538e985704ce18",
    "jobs420.json": "cfc6ebe3e5a847d6f112273aad1eefbb9a9a40ede729421d19f0eb3b37838824",
    "kit410.json": "e8b366f13826a796d8d4a6a0ad71c668bd9e4652bf80c83c01628883bb5ed624",
    "kit410.py": "d5c1f348a1c0b3c8e546d47b4f76a95bfc288bb6e85ba507845f75700e2fa52f",
    "launch254.txt": "e31852cce8fea0559e6919c0260435b1641522358e1ddd2c4ce6a4c261940f34",
    "lesson291.json": "7010628da8ef3ff590dd55e4845cc3bcdb8b73c4b8aa55246dbbd66fb9050f04",
    "lesson409.json": "8f1c22cb0510d996f0ab38a7f1c371446472270b54fcb9be28f0c495a4aa3c60",
    "locked411.json": "7836eb6ebd20f7e164a8949ed6b2404a52e83b3c08e0b5af49e1069fcc653b03",
    "locked418.json": "d5b6d436cbd3e7c47904954c4140a2fdbb7a97fc39ebe668722f2663b20af9b7",
    "machine416.json": "7243f3ab14e9173e799823bb19202a3316bc143bc90448c17bb0b6988cfb9c5e",
    "manifest413.json": "9e15cf79c3be5042838f372e07fc5aae59d303688e22785a80a6010c8db43a98",
    "measure416.py": "7081a70c5ac5464e1f4b84f950fbcc9c0337f2f877ce4e0562d491db234d0123",
    "mmq-load-tiles.cuh": "2583bb2f978afafc8bbcd9cba40e4cd7c1abbecfaba1bfc93bb2b420ee31f283",
    "monitors420.json": "9ecb491c6cd3b60a9ce3470401b92412d4b1cb140483e74cab4181bae956c82c",
    "native420.json": "387f1ef2fa447486458ed02ab6ebdfec9596f92c5485980924da65d81a97ffd3",
    "observed421.json": "3888b8bd8ffd398c98c4b106ec6bc6eced57693fc07f5872e792a2e0d086b084",
    "oracle414.py": "54b2bc14cf8634064fb0751f9b68bd55bd402f5fc7afbb0cca150f320998a8d7",
    "physical294.json": "79705174be8f8ea3d35d8a9f80c8292467343a33ee3032e783185b0467dfbe38",
    "plan413.md": "ca5954f091234d1413f9a66020c269afec2a4c3d77698cea3698333a1d9fc2de",
    "policy292.json": "aead6b704d3fd0a897213b8d34c111b1371f1c512aaecb4426a42da98098e42e",
    "policy410.json": "0b65994749745288a3aa872109d9d198f10ef063d639692c0f7bbc059a5bfbdf",
    "policy417.json": "05243a6cda20647b65a1f65191675f31c1dd3bb237e48bf92f1f780e812df5b6",
    "pre292.md": "b058e1544ac9fc8d42f46d9b1b91ec8a883d431af05c18ba1fe0de40284f5c03",
    "protocol410.md": "a94a073d5f4a58c72ac486e1a3ebe3102225493518aa77b6a412cb4038346477",
    "protocol417.md": "94e89cdab1b1ad9c923c1e77de22f7f3a170e85f92c1cbc4a783068e6c90f47d",
    "protocol421.md": "45dbe4007eddc191473dcd5730a9323828398e9b369e2a41db857922ed8b7302",
    "record413.py": "ad7b7f2dd7cfcdac2182beb0d33390d9e4b17caa6960602ef2435389ab1f9019",
    "redist1281.json": "249e28a83008d711d5f72880541c8be6253f6d61608461de4fcb715554a6cf17",
    "repair419.json": "ab1513ef02e0b1be94182da6ef5a6653b47e9bd4199760d58ca99a5fcd7d9f2c",
    "repair419.py": "0d5f85fa4d820cff8915b512d77c4f085d0b575564496b6f63a9ecbc12c95dc7",
    "sabotage421.py": "4ced38388d892bfb5fce1ee14b7c9a372e3719d77502fd5f189543bc03861be6",
    "sass-l.z": "72465680c291a0f6bf65b464beff709b343d91bab85d5e4a698f506a8af7bfcb",
    "sass-lx.z": "2e5f92ad60cee18801c7b0b02720161698c1838e1278c90c47cc6b8c276da6c8",
    "sass-lxb.z": "d10a2c3f889481d70b73092a9e8f5283fe010a5e95bfcf29c7e629cc3eef035e",
    "sass-lxm.z": "68629b51b935bd078174b368361075e462a81614010a6d07c55e8c8adbbb059a",
    "sass-lxmb.z": "6fc48c79c45fa25aa53bcd68eda6e2f3bbb91744a06e562ec49104aa1bf99c52",
    "sass-lxy.z": "4f11bab9d0e8008bf93d523419dbf4926424d2114958af2a40f2f6a30765a2d1",
    "sass-ly.z": "084dad357511b6d8c7ef7cd388f5d0f8cb7f0dbf9ed19fb76eded9138ce1f6a3",
    "sass-packed.z": "15d7a2b038e0af126f936a0b89e0c302afeeec1cb85ebb2f450e48def657873e",
    "sass-wide.z": "e05faf5427190a2e8aa022b7d1d13b5a79c22b5f814396c3aa967221074d5546",
    "sass-x.z": "bd74a55c1780ca7598159f82b7a878b531e82f979477a3b278e3d20d74ecaad5",
    "sass-xb.z": "4509c96cac138ad28db40ef639bf7a3c9ad8ddc4675fcda45817f94302b8fc37",
    "sass-xm.z": "cc0986c425c87b1333d58e0a06f625b1b8281280db5e0f9eb63672563f7d4efc",
    "sass-xmb.z": "f9c055482e980b0ddfcdf9091ee88c7cec9a9f62037ae0747144dbac69a9ab1d",
    "sass-xy.z": "9e24a152f10797eb00a91c7ee5e3eea04bc03cbe13b1d954c2ed74b9e141f3ed",
    "sass-y.z": "2196681cb4a38c0f6ae210e4f2d6abe92fdc86b56a75a98267f2a486797889d4",
    "signatures420.json": "20ed41a9a83d47197efffca5409f6c65f335acf95dd25dd25be1d26568664dd5",
    "source413.json": "c9c88e52540ac305174b63f283440f64c21ebeb2d004ae64b717527c54708b61",
    "steps293.json": "80515da5a86d32dac7171913f8d28ed74ba72c18eabfacb0fcb58880e92dd7ec",
    "steps411.json": "9616f0385b86708beb14a984c01832a869c59d60a15bb435f3ca4014c2fdc639",
    "steps418.json": "cfe288b95d7d15dfae115b5e13f0599966059eab558a6eb3facb9ee591c882cb",
    "stock293.z": "5d691ee26436e6b49c29f64e997f43621a26675183e2eb06f06119ab69ceff43",
    "unused410.json": "e91d8ddaa794ebf0c408ba585316e1c9564820472258b542104d722c8f6f07d7",
    "window414.json": "8a4b8c64b2a14cd2fc4e2b396de87dcdbfc20aca1e96aa2ff06c0e0618aa9652",
}
OTHER = {
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "ironmule/arrival_forecast.py": "cc92b38f93ca9ee741bbab9fdeda2f2a30ac629f1213c37d3e713ba534fa642a",
    "ironmule/arrival_plan.py": "60558ed010ac03ed7b21ef3f7663c2892e6f14e30ab985606f9c140c08845bb0",
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "ironmule/ggml_engine.py": "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
    "ironmule/matrix_experiment.py": "c9d72173d29aeeba1ec0629f45423a3fd8f01b894420c852aa3a3b649ce4655b",
    "ironmule/matrix_layout.py": "2f362f45f39a07a22a80249874bb380011b4486d5547577a521b300f8a066e78",
    "ironmule/partition_probe.py": "c93bd275d5d59973beca883b583e6a8ac37c174f2b9c7e8ad5333927f57bef05",
    "ironmule/partition_reduction.py": "ab972effa3b394f4f92abe21d4bb9403195598c97bdbf9c0a28a5be9e8e9ce75",
    "ironmule/trial_ablation.py": "7aaf349d4776b89d6830dd11b1446e74f29de9d84d2fd33fb1e82c24806bacf6",
    "ironmule/trial_book.py": "de61a3a078f5478f42fb3e7670a0be5e44d44455a40392b62f4f822b7aa0fecb",
    "ironmule/trial_coverage.py": "224fe900a44153fb98bd9570ea2af1198ede0ac85846366b6a8f806670a3bb0c",
    "ironmule/trial_curve.py": "340fdb7b701a37924aee1ad78a5b2c1ca8177f6262875869b3f0f6cf5c5d2a3f",
    "ironmule/trial_evidence.py": "03c2f2a108b98130b95d8715edfba6aa5297d89d84403f74163bf27c7f2990e5",
    "ironmule/trial_history.py": "245dc35fccd4dffc50af57b91b410c7ff5fcd8f52cc927c9a4cc6efadcca136b",
    "ironmule/trial_policy.py": "d48eb4e43f6ad5bff9f131026eb703b2168f997a8307c3ed5626821398f63b83",
    "ironmule/trial_replay.py": "f186ca6faa174adfb25b6fb6ebc79ee456995bdb04ef3b57ad05c0a1aefc1681",
    "ironmule/trial_risk.py": "2a73266d5edf71a832a3a75d7bac4b2e8f16da0387eacd17d126cc8521f7d375",
    "ironmule/trial_tree.py": "69f50c304e8c04f25b936d717fd8c6e2a7c1151f8e2dac8e7726f7140f5c71b9",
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
    "tests/engine/test_matrix_experiment.py": "88f1dec26d9953ef6615b70d0cc745e0c6848a19877b2f65cff71c16abc73ab8",
    "tests/engine/test_partition_effects.py": "465275a45c71d051029bfd6f22de8ec3e6f4803c2c1762d0b6342d53675ac99f",
    "tests/engine/test_partition_probe.py": "21757de4c0322f7893a045a9581f5ac54144792464a7dc94aeacee4624b77ea2",
    "tests/engine/test_partition_reduction.py": "e3148bd719b9065aa9b410ccf292c31fa25416bc92aefa98efd016df62184015",
    "tests/engine/test_partition_repair.py": "983a0a8047bb7f9efcc016db76007b6779bb2ac617e6add623d2ceb002b07741",
    "tests/engine/test_trial_ablation.py": "b7c6bf9f21c35d2c4a56b1450392e6598ad2e96a3a574915ccdb5a8249a458ec",
    "tests/engine/test_trial_book.py": "fa4bf02d792ab80e4372b20c558aa631cf8fd5afa578fdbf2e1ce99ae4aae438",
    "tests/engine/test_trial_coverage.py": "6e9114756a0b0ef8358f9f084fb91315865094760663068fe999887f3aa8f36f",
    "tests/engine/test_trial_curve.py": "374313de281c6ba6708191dd09c73e5b8713872bb96001033aef68e3a4363bb4",
    "tests/engine/test_trial_history.py": "f8e89cf39733a9b4db25fc48f3244b15993c7eb56fb3a0bf26347cbfbeec592d",
    "tests/engine/test_trial_policy.py": "4d16f4470163e6c4e4fb1d2512ea939181a5bd5c6493db2bcf250841722b0c77",
    "tests/engine/test_trial_risk.py": "c52e91a2952792a2c0d92d89519e89b0ceada800e423d9e9298211baf8b7d16f",
    "tests/engine/test_trial_tree.py": "5792e25456509dc62bed8cb985f0b484555f0d218f422c5126cd6a72fbcd8d27",
}
load = prior.load
same = prior.same


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    report = research.reconcile(raw)
    same(report, load(raw, "attest421"))
    edits = load(raw, "changes421")
    need(
        set(edits["cases"]) == set(report["study"]["address_models"])
        and all(
            sum(v.values()) == 26
            and v["source_weight"] == 4
            and v["wrong_gate"] == v["wrong_dot_order"] == 1
            for v in edits["cases"].values()
        )
        and edits["semantic"] == 208
        and sum(edits["material"].values()) == edits["transcript"] == 728
        and edits["material"]["changed_namespace"]
        == edits["material"]["recomputed_exit"]
        == 135
        and edits["material"]["tamper_result"] == 6
        and edits["measured"] is edits["adopt"] is False,
        "counterexample coverage",
    )
    need(
        sha(encode(report)) == load(raw, "observed421")["subject"]
        and report["activation_allowed"]
        is report["grant"]
        is report["qualified"]
        is report["device_execution"]
        is False,
        "unaudited trial",
    )
    accounting = load(raw, "account422")
    same(
        [accounting[k] for k in ("release_cents", "launch", "observed_only")],
        [0, False, True],
    )
    need(
        len(accounting["sweeps"]) == len(accounting["events"]) == 2
        and all(
            s["account"]["pods"]
            == s["account"]["safe_cents"]
            == s["account"]["current_usd_h"]
            == 0
            and not s["account"]["final_invoice"]
            and not s["account"]["launch_authorized"]
            for s in accounting["sweeps"]
        ),
        "cost uncertainty",
    )
    # A launch hint may be accepted by a particular compiler even if it
    # occurs twice. Keep both data points, prohibit downstream reuse.
    emitter = research.cross.device
    design = emitter.planner.plan(raw)
    stock = research.review.plain(raw["stock293.z"])
    eligible = []
    blocked = []
    for arm in design["order"]:
        code = emitter.generate(stock, raw, design, arm)
        name = emitter.name(arm).encode()
        stop = code.index(name + b"(")
        start = code.rindex(b"template<int J>", 0, stop)
        declaration = code[start:stop]
        need(
            sha(code) == load(raw, "begin418")["sources"][arm]["header"],
            "different declaration",
        )
        second = report["study"]["second"]
        row = second["images"][arm]
        if declaration.count(b"__launch_bounds__(") != 1:
            blocked.append(arm)
        elif (
            arm in second["consistent"]
            and row["extra_bank_rounds"] == 0
            and row["coordinates_verified"]
            and row["producer_audited"]
            and arm in report["study"]["address_models"]
            and second["predictions"][arm]["delta_from_parent"]["loop_sites"] <= 0
        ):
            eligible.append(arm)
    same(blocked, ["lxb", "lxmb", "xb", "xmb"])
    same(eligible, ["lxm", "xm"])
    return parent, report, edits, eligible, blocked


def diagnose(results):
    parent, report, edits, diagnostic, blocked = results
    study = report["study"]
    device = study["second"]
    proof = report["evidence"]
    stats = proof["instrument"]
    learned = study["forecast_feedback"]
    need(
        learned["static_regret_sites"] == 1
        and device["consistent"] == ["lxm", "xm", "xb"]
        and device["predictions"]["xmb"]["deviation"]["loop_sites"] == 34
        and not device["device_execution"],
        "unexpected reconciliation",
    )
    return {
        "identity": sha(encode(INPUTS)),
        "prior": PARENT,
        "trial": PINS[TRIAL],
        "metric_deltas": PINS[TRIAL],
        "level": "paired_compiler_interventions_and_isolated_cpu_simulation",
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
            "identity": parent["report"]["identity"],
            "hardware": parent["report"]["hardware"],
            "engine": parent["report"]["engine"],
            "scope": "compiler_sm86_j8_q4k_ds4_and_host_projections",
            "host_identity_scope": "inherited_four_block_CPU_context_only",
            "toolchain": PINS["kit410.json"],
            "bound_inside_archived_markers": study["q4_bound"],
            "GPU_effect": None,
            "controls": 2,
            "orders": 2,
            "controls_scope": "cpu_capture_trajectory_only",
            "static_controls_reused": ["wide", "lx", "x"],
            "images": 14,
            "generated": 13,
            "compiler_ns": sum(x["summed_compile_ns"] for x in proof["cuda"]),
            "instrument": stats,
            "host_runs": sum(len(x["order"]) for x in proof["simulations"]),
            "compiler_failures": proof["technical"]["failed_compiles"],
            "workers": proof["processes"],
            "rejected_mutations": [edits["semantic"], edits["transcript"]],
            "account": PINS["account422.json"],
            "static_delta": {
                arm: v["delta_from_parent"] for arm, v in device["predictions"].items()
            },
            "active_time_ns": None,
            "ttft_ns": None,
            "new_gpu_actions": 0,
            "diagnostic_only": diagnostic,
            "duplicate_annotations_blocked": blocked,
            "risk": "bound_annotations_must_be_unambiguous_before_hardware",
        },
        "episodes": [
            {
                "question": "which_coefficient_and_load_placements_reduce_static_work",
                "before": INPUTS["attest296.json"],
                "interventions": PINS["policy410.json"],
                "evidence": PINS["machine416.json"],
                "predicted": learned["predicted"],
                "actual_static_min": learned["parents"][0],
                "static_regret_sites": learned["static_regret_sites"],
                "added_control_flow": learned["omitted"],
                "counterfactuals": PINS["policy417.json"],
            },
            {
                "question": "isolate_coefficient_store_conflicts_from_register_pressure",
                "before": PINS["machine416.json"],
                "protocol": PINS["protocol417.md"],
                "predictions": PINS["policy417.json"],
                "scores": device["predictions"],
                "crosses": device["crosses"],
                "spills": device["known_spills"],
                "evidence": PINS[TRIAL],
            },
            {
                "question": "do_the_pointer_and_rounding_models_agree_on_new_inputs",
                "inputs": PINS["expected414.json"],
                "same_yield": PINS["groups413.json"],
                "address_challenge": PINS["protocol421.md"],
                "probe": PINS["changes421.json"],
                "evidence": PINS[TRIAL],
                "hardware_evidence": False,
            },
        ],
        "avoid": [
            "interpreting_static_sites_as_elapsed_time",
            "inferring_occupancy_from_a_launch_bound",
            "training_on_offline_proxy_gains",
            "discarding_failed_treatments",
            "using_a_foreign_reference",
        ],
        "unresolved": list(
            dict.fromkeys(
                [
                    *parent["unresolved"],
                    "active_J8_device_fraction",
                    "GPU_numerical_contract",
                    "warp_visibility_and_latency",
                    "local_full_model_generation_test",
                ]
            )
        ),
        "required": "independent_device_screen_and_fresh_local_qualification_only_with_coverage",
        **p.plan.DENY,
    }


def remember(store, folder, *, checkpoint, lesson):
    return paired.remember(
        sys.modules[__name__], store, folder, checkpoint=checkpoint, lesson=lesson
    )
