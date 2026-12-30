"""A local, non-activating link from numerical checks to compiled exchange and staging obligations."""

import sys
import zlib
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_equal431_memory as prior
from . import dream_group_record as paired
from . import dream_offline_record as journal
from . import dream_warp436_study as study
from . import dream_warp437_faults as faults
from . import dream_warp437_scope as scope
from . import dream_warp438_decision as choose
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "f2fc957f28e75edc22e4356c0b9e020dae869ad31941c26a3e821799bf919fac"
NAME = "warp439"
FROM = "equal431"
PREDECESSOR = "lesson431.json"
PRIOR_TRIAL = "attest429.json"
TRIAL = "attest436.json"
MODULES = (
    "warp439_memory",
    "warp438_decision",
    "warp437_scope",
    "warp437_faults",
    "warp436_study",
    "warp436_audit",
    "warp436_delivery",
    "warp435_receipts",
    "warp435_origins",
    "warp435_channels",
    "warp435_addresses",
    "warp435_fold",
    "warp434",
    "warp433_build",
    "warp433",
    "warp432",
    "recall",
    "group_record",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "account422.json": "4f019df3e6c64aa6c452eaebdf5f247e89bc78bef56cc025de43cc32035a96aa",
    "archive435.py": "22f84c33640d8a40ece6e2264b43ec18ae0327d5b543753a8de88e5fd756ecb3",
    "asm-l.json": "d387c15a2fa1641245f9c7e0ca5b2ed738cf27e5853711905aa72e1dc6ae3490",
    "asm-lx.json": "49388fc2e66d274e3a4dc83fca9ee51bea664ff16eb5f7f1a3130dcc1e930582",
    "asm-lxm.json": "3f6b6cf8986bf639f364532230c889ba4d97e3190016299a8db09980a2b61dfe",
    "asm-lxmf0.json": "724431cda51160a64e54f4c5708b683e8d7592f5b0cb8ce9b196b7a6d76e9022",
    "asm-lxmf1.json": "c0c9a7222dd9880a35fd4b88d9347683c3982eb5a517b5da23cb12037c0c0a64",
    "asm-lxmh0.json": "9c69934ec2dc7e5d2d5dddabe8cd75469fe3ea8a61b1d831ea25356ab47fcbc1",
    "asm-lxmh1.json": "41fd23de1951146116dc167480135ebd14c5e2d2a149f670185503f3fd0ca317",
    "asm-lxms1.json": "dca8340ae6e5c8967e789038b0e974b5e098e820ca485a06cef4fe633ef5396b",
    "asm-x.json": "77b46b2e2c3636a4502de8cc4593345bfa9e7aa1b40296a1e97bd836ee4ced5d",
    "asm-xb.json": "01720cd14f0940acc545481edebda1e407045b82f6e5292fb87020df0564ac4b",
    "asm-xm.json": "ce25d69d34dca6c147129d423fb2384f951e2d8632ead098153c1f6612140838",
    "asm-xmb.json": "21ae115d7fea5b483219b56b8ed5cd45a77395e61b0044dd3c204e5d745c4067",
    "asm-xmf0.json": "df0b2a8fb72a0c1fce139ce6d97691ebccd209e78b243278193080a82a4b05f4",
    "asm-xmf1.json": "639c94b5d1187d18e27aa1a6184c664be6d5a70f0a543b0638bf0df4f673a002",
    "asm-xmh0.json": "21e5460f65e855a64223b028fa3efa3e024902b17ddefc9d7fd3aba3953f7a20",
    "asm-xmh1.json": "c07d4ed1cd831062a4bf0bbfd13a438241730d1076f8beb373d292c92fa31b01",
    "asm-xms1.json": "99ccd4707ca60248908e4a7d68dcd586a1bd2f0215d7c2f45ee7b5c74e3ddd6a",
    "assembly434.z": "cc9d84f681f63f078bae83c9e0064213b8e878c4d50bc423b027f1ad6a468e8d",
    "attest436.json": "04147740d26fb6cdd06bb09eb346b45410e5c9c0af6d517eb0c8de13738602e5",
    "baseline436.z": "15ab2f58a859cb953e7b1e0f077403f033ef68272c6b2b556606c5f18ed1fe65",
    "before438.json": "6989b3e36a071f0bea33d4f6ace9225015607516b3fce8a44b2ec31735f73f8d",
    "begin293.json": "1b790cddeee6121082c8b6143602c2395d82bd3d0138cc301406043f5de2e082",
    "begin418.json": "0f757f27826e462e6db1325ef391efd496f3fc5ef5d798a8839d3950070f3fdb",
    "begin419b.json": "87b2012960e39b3096c3e763aa9771871ccc18e2ee5ae509a280d10e20da11dd",
    "begin433.json": "fd5bce52a2cb8d10deb4d4c52da0cbcb90b9869d6bf4de6e54a88bde71c550df",
    "begin434.json": "c8f4ce46ca410a1a3bd28bcf264e5ffeee528fd3d8643cc33cb798008aa30d4b",
    "build434.log": "ecc30b0c08a8a1bcda7e72be7392df316da5d9a7319a1bbcd9c56a53a1df144b",
    "catalog432.json": "64f87ca036e33ca83f8d52fe10c8d029b2bbc300e65326b32dc5dccb82598a5a",
    "cc434.json": "44d4a9ab595a130198ae52aea6ab5080ce71628812a0463851c2f89b106083c2",
    "checks434.log": "bb0a495ae8bc1d64de7251b85e0fd5bbad2ff05cea10845bca0345e3ef16dc28",
    "common.py": "1a9ce3da17303adffaaf0b70f5c2e38c865de4786c5c37ba8532eddcb1debef7",
    "corrections439.json": "9dcf15d3dc6380ea04f69b8339eced8059b4d9c284a09c584b267f221757b0f9",
    "counters435.md": "88f8d2669aa7e47ae94c8dfe0fbd5ab8e7e7fd75b3828330c11e249ad28bb059",
    "cpp434.z": "fdaeb61607525ccd2d3469b867138cea319ba94d520e130884009458523ae2bf",
    "decision438.md": "fd007be470642b5bf04b245d6a08ac7bf855cb67efa1a14b414a99514aaca407",
    "disasm433.log": "f8412a3e6cce1509f5e5a9ac31b9d6e23445ff47b3ce2c1d705aadf6ffbb07d0",
    "disasm433.py": "302b9349459b0e952ceef743bf3295564fc8f74047af6803d71b33a306165578",
    "entry-lxm.z": "fb0db8b69e66d405044e97dcd560d9450d31e3d78a5309d975c3338f3ba8ace8",
    "entry-lxmf0.z": "0700a294ac9965a77fa3ff05d656016c29fb2152568b54ba354575e4d583d9e1",
    "entry-lxmf1.z": "d7ef02db2d1834590d25251a0d7ab56258c4ebc1e638976de5901f44f4c24c85",
    "entry-lxmh0.z": "935d2f030c72aa623b5e3fbaf2d05f2a7ed8604b83cd0b37e83d71d53eee2aec",
    "entry-lxmh1.z": "8219f1bd7d3fb6624979d49d120392ca84b140ee79154dad31668ef095fc115c",
    "entry-lxms1.z": "f356e2c08024dcb98070683573bca71987aa2edc1092fa5a492ae4c2ed65fa7e",
    "entry-packed.z": "572382272df23278b69203b6e94569c136be2dfe515692197338a7caacaec39b",
    "entry-wide.z": "419cba5947b4d24ce264ca6c9d3590c735489c8315c513243e09976dd950ce4e",
    "entry-xm.z": "3f5986563adc8af01e3505207991618cb71c54cfdd67d4831ad23e632b47907f",
    "entry-xmf0.z": "1a0fba3a533c5e3b0e1be524f3a9a636d183133be2c92e8e3e2a27a282193e3a",
    "entry-xmf1.z": "2c16c177d144d3d2a87eb89546b558430f1579e2f9d2eb2d54ae2592275c409a",
    "entry-xmh0.z": "158877d2358836df5cf92672ee554a0ca17ac4650d17bcd407b58d970ec6e0a6",
    "entry-xmh1.z": "b299638f89ee4273882a5b8ea4b8af8f11328d291615d589d3b7e95e4a60316f",
    "entry-xms1.z": "0761b64d2a7897c2166353bb3056d53ee6204c3720fd795b2c8293bd5e70f532",
    "expected414.json": "dfb34f8690a07029dd29d49be10f94e7d7ceaa0122e386cf85720ad95968b957",
    "exposure437.json": "f04975b7ccfa3b7504aaab6b76aa0983be181f0b9ec7d38d0d74b702f3a06d35",
    "extend438.py": "c8d0c93205d7c049600866fbb8f1432dd48f19005d75f61c851144d057ebbc5d",
    "fault437.json": "e0a41a857ccefb09a7abe350d43a662fee793df1b20512b6da2e00d2cf5b98a7",
    "forge433.log": "8d69eddb191000cadcad60492380a3210d57da2920d478eb04507f408510ce29",
    "forge433.py": "466f8b9309154540a401dc6f2db9dbe9efaeb45c0fb48cb2cf977504b2a4bc55",
    "future438.md": "0fdc13a74b6604591ccfa5845a5c1adc3e5a732f9eeef3411af024ceeece75a3",
    "groups413.json": "12a0c584791d673f3fa5d228a5618c47616da9c0703582f988950f9a35a644b5",
    "header434.z": "52168bd301bfbd6168b50420545ff7693e51ea0e172271179c02e5f3a45c14ed",
    "host434.py": "836858d7b1797089f5a08c22ebcdff317a9ccb2e4957db758265a49b811e654e",
    "images280.json": "8b343271a88c541ef6da77db07045f5e0e88fa2295321b0467b42592bd5cb23e",
    "images294.json": "162e6589e2011820f6fa4028a39f01ec5d22337746a0d6a53af4d583d2ff77b5",
    "jobs435.json": "6fceaffc3d5189cdcf97bfd4c8f8a80277740aa7597653a4f03b8e72a7f8aaad",
    "launch254.txt": "e31852cce8fea0559e6919c0260435b1641522358e1ddd2c4ce6a4c261940f34",
    "lesson291.json": "7010628da8ef3ff590dd55e4845cc3bcdb8b73c4b8aa55246dbbd66fb9050f04",
    "lesson431.json": "7d1c23d44ecaf61173631192becd61cd927836af54265c946c431ad19ddcc3fc",
    "local435.log": "8f8098eba576e113ad33c4681196d99076fe6aaaf25d6ef324ac2f5bb65dcea5",
    "locked433.json": "62f5462595dc8fbb270ab8cdbabb293482f7b8f833d896c6763a0ca35901fd0b",
    "machine416.json": "7243f3ab14e9173e799823bb19202a3316bc143bc90448c17bb0b6988cfb9c5e",
    "mmq-load-tiles.cuh": "2583bb2f978afafc8bbcd9cba40e4cd7c1abbecfaba1bfc93bb2b420ee31f283",
    "monitors435.json": "d5f6da0c76e11a406542367c67a337175e3933d58d1b73b3be9a495ddf44283f",
    "native435.json": "7104b4e66865c68289ed74f79b1d2229af1b7a528175294a08e2537353888a9d",
    "next438.json": "d939937b59c198fd9b560b9aeb89d007d18d8cb3d0308587ba08f0bc350b4b4b",
    "policy292.json": "aead6b704d3fd0a897213b8d34c111b1371f1c512aaecb4426a42da98098e42e",
    "policy410.json": "0b65994749745288a3aa872109d9d198f10ef063d639692c0f7bbc059a5bfbdf",
    "policy417.json": "05243a6cda20647b65a1f65191675f31c1dd3bb237e48bf92f1f780e812df5b6",
    "policy432.json": "e0476bba1faca9b5528e5b217ced19fd0be7251399c8840ca72db5123c5d2d06",
    "positions.json": "36dfa9b078bcd1e15cd921dd28da18def7f43b6c7325843da90dc7fdef28d056",
    "pre292.md": "b058e1544ac9fc8d42f46d9b1b91ec8a883d431af05c18ba1fe0de40284f5c03",
    "prior439.json": "018153db70c94e392b8cbdfe8f67beafb4b3b6a8ab541a337e7d2bc9576414a8",
    "prior439.py": "dff2728cc50b32518161a8c46ae7cc3502f06c798cb12fafd203cf3c805f2e7d",
    "protocol410.md": "a94a073d5f4a58c72ac486e1a3ebe3102225493518aa77b6a412cb4038346477",
    "protocol417.md": "94e89cdab1b1ad9c923c1e77de22f7f3a170e85f92c1cbc4a783068e6c90f47d",
    "protocol432.md": "95ac0f37b3c31dbad53c20ea082e34321922c658d4dd87d51c099d99b53cf3d9",
    "review436.py": "bcaff8b1c2af4e616d029dcc9a271af1bf74608851481dcd84076a103d490424",
    "sass-l.z": "72465680c291a0f6bf65b464beff709b343d91bab85d5e4a698f506a8af7bfcb",
    "sass-lx.z": "2e5f92ad60cee18801c7b0b02720161698c1838e1278c90c47cc6b8c276da6c8",
    "sass-lxm.z": "68629b51b935bd078174b368361075e462a81614010a6d07c55e8c8adbbb059a",
    "sass-lxmf0.z": "3db3dc8a377b68f88b17250f6aeb02d6894171cdd9c8039c31909cfb7892bceb",
    "sass-lxmf1.z": "6386418ce6e5660b1d90afc6eebcad9affb93fa8c9f8b7ede9508c511db39198",
    "sass-lxmh0.z": "6a1ed6f241a4a1d8772a3ccfb0d0808784335d1347fd04da326bced3aaf5f7bf",
    "sass-lxmh1.z": "f90876dfc95d6d8f42f9f1ca85288d005a08325cf73973a9f08e464170e8e984",
    "sass-lxms1.z": "fda741bdc901c488fbfa1e458b85cad4111b56cea407d18118f70e9dc8d3d473",
    "sass-packed.z": "15d7a2b038e0af126f936a0b89e0c302afeeec1cb85ebb2f450e48def657873e",
    "sass-wide.z": "e05faf5427190a2e8aa022b7d1d13b5a79c22b5f814396c3aa967221074d5546",
    "sass-x.z": "bd74a55c1780ca7598159f82b7a878b531e82f979477a3b278e3d20d74ecaad5",
    "sass-xb.z": "4509c96cac138ad28db40ef639bf7a3c9ad8ddc4675fcda45817f94302b8fc37",
    "sass-xm.z": "cc0986c425c87b1333d58e0a06f625b1b8281280db5e0f9eb63672563f7d4efc",
    "sass-xmb.z": "f9c055482e980b0ddfcdf9091ee88c7cec9a9f62037ae0747144dbac69a9ab1d",
    "sass-xmf0.z": "e9ad3d7926802fc8423f7b487377e5d17ef38cad11f00da7032700f05bffaaaf",
    "sass-xmf1.z": "ffa41c1e9580163d137e1bfb9bc25cfebf766fe587db4994be039e97560d7fcd",
    "sass-xmh0.z": "e36c4ffa59ee0ac9c50c4d7ec1764c9bf7c6494fef2db5c274b38648e2031663",
    "sass-xmh1.z": "b8fe1d53e69b778811b897f809311a3a2ea08309ac1dec3d5ab69e94cc8cdc41",
    "sass-xms1.z": "b6d491fcda4ed2a1596d6030a5ab7913773fa1999c9a8496e7be00a0f67bebb1",
    "scope437.md": "736677b90a9a63d14fbd4c9d3d243ed99c5b8fc80a9289e119752b311f6ab16b",
    "seal435-log.json": "f48463e4258c97cf1bb95ec6c8069b155277861816a602f326f33c6c4dadbeba",
    "signatures435.json": "04c4571d676200ae1659b82c2537538a6f76123977e9dd5e8e164aae6c1ddb93",
    "staged432.json": "235d259d7e468e57d402549b036931e032c1934aaf70d1369e58b43d7da19b00",
    "steps293.json": "80515da5a86d32dac7171913f8d28ed74ba72c18eabfacb0fcb58880e92dd7ec",
    "steps433.json": "a5b17391f44a859baacf4923344dfda2c60cfad5b440b3129de8be3d3af66840",
    "stock293.z": "5d691ee26436e6b49c29f64e997f43621a26675183e2eb06f06119ab69ceff43",
    "transfer.json": "dee97702d6c7686c52a05c9e994ffe4b36fda0fbf9a1782a85f2565b10f90ec7",
    "unused410.json": "e91d8ddaa794ebf0c408ba585316e1c9564820472258b542104d722c8f6f07d7",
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


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def negative(raw, images):
    plan = study.planner.plan(raw)
    cases = {}
    for arm in study.ARMS:
        if not images[arm]["unresolved"]:
            tests = faults.challenge(raw, plan, arm)
            need(
                len(tests) == (20 if images[arm]["mode"] == "shared_float2" else 24),
                "lost fault",
            )
            cases[arm] = tests
    return {
        "cases": cases,
        "count": sum(len(c) for c in cases.values()),
        "device_execution": False,
    }


def corrections(raw):
    record = load(raw, "corrections439")
    need(
        record["resampled"] == 0
        and record["additional_compilations"] == 0
        and sha(raw["baseline436.z"])
        == "15ab2f58a859cb953e7b1e0f077403f033ef68272c6b2b556606c5f18ed1fe65",
        "unbound adjustments",
    )
    snapshot = source.PARSE(zlib.decompress(raw["baseline436.z"]))
    prior_sources = load(raw, "staged432")["code"]
    need(
        len(snapshot) == 26
        and len(prior_sources) == 20
        and all(
            sha(snapshot[Path(k).name].encode()) == v for k, v in prior_sources.items()
        ),
        "changed early version",
    )
    need(
        all(sha(raw[k]) == v for k, v in load(raw, "staged432")["inputs"].items()),
        "changed early input",
    )
    current = {Path(k).name: v for k, v in OTHER.items() if Path(k).name in snapshot}
    need(set(current) == set(snapshot), "unavailable verifier")
    changes = {
        k: [sha(snapshot[k].encode()), v]
        for k, v in current.items()
        if sha(snapshot[k].encode()) != v
    }
    same(changes, record["updated"])
    pinned = {Path(k).name for k in study.audit.evidence.SUPPORT}
    need(not pinned.intersection(changes), "changed treatment")
    return record


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    same(sha(raw["account422.json"]), prior.PINS["account422.json"])
    account = load(raw, "account422")
    same(
        [account["launch"], account["release_cents"], account["observed_only"]],
        [False, 0, True],
    )
    corrections(raw)
    same(faults.previous_addresses(raw), load(raw, "prior439"))
    frozen = load(raw, "before438")
    result = study.review(raw)
    same(result, load(raw, "attest436"))
    jobs = result["receipts"]
    host = jobs["projections"]
    need(
        jobs["supervision"]["workers"] == 105
        and host["simulation"]
        and not host["speed_claim"]
        and host["checked_projections"] == 12
        and host["values_each"] == 886784
        and len(jobs["images"]) == 10
        and jobs["preserved_per_image"] == 128,
        "missing process or projection",
    )
    analysis = result["analysis"]
    error = negative(raw, analysis["images"])
    same(error, load(raw, "fault437"))
    groups = scope.analyze(raw)
    same(groups, load(raw, "exposure437"))
    design = choose.next_study(raw, result)
    same(design, load(raw, "next438"))
    panels = design["panels"]
    arms, pairs = choose.experiments(panels)
    same(
        [panels, arms, pairs, choose.PLAN, False, None, 0],
        [
            frozen[k]
            for k in (
                "panels",
                "arms",
                "comparisons",
                "registered",
                "launch",
                "elapsed_ns",
                "observations",
            )
        ],
    )
    need(
        jobs["start"] < frozen["at_ns"] < jobs["end"]
        and frozen["at_ns"]
        < min(load(raw, "asm-" + k)["start"] for k in study.planner.ARMS),
        "late registration",
    )
    return parent, result, groups, design, error


def diagnose(results):
    parent, result, groups, design, error = results
    jobs = result["receipts"]
    analysis = result["analysis"]
    images = analysis["images"]
    observations = {k: study.cost(v) for k, v in images.items()}
    active = design["selection"]["for_followup_only"]
    panels = design["panels"]
    return {
        "identity": sha(encode(INPUTS)),
        "prior": PARENT,
        "trial": PINS[TRIAL],
        "metric_deltas": PINS[TRIAL],
        "level": "checked_host_simulation_and_compiled_program_interventions",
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
            "target": "SM86_Q4_K_up_gate_J8",
            "identity_scope": "historical_CPU_identity_without_device_transfer",
            "original_projections": jobs["projections"]["controls"],
            "host_projections": jobs["projections"]["checked_projections"],
            "values_each": jobs["projections"]["values_each"],
            "simulation_only": True,
            "built": len(jobs["images"]),
            "supervision": jobs["supervision"],
            "worker_interval_ns": jobs["end"] - jobs["start"],
            "archived_rechecks": PINS["prior439.json"],
            "negative_probes": error["count"],
            "closed": list(error["cases"]),
            "unresolved": analysis["unchecked"],
            "static_table": observations,
            "frontier": analysis["static_frontier"],
            "metrics": analysis["dimensions"],
            "forecast_counts": analysis["forecasts"]["counts"],
            "missed": [
                [k, key]
                for k, entry in analysis["forecasts"]["comparisons"].items()
                for key, m in entry.items()
                if m["met"] is False
            ],
            "structural_effects": PINS[TRIAL],
            "interventions": len(analysis["interactions"]),
            "complete_cubes": sum(
                not r["missing"] for r in analysis["interactions"].values()
            ),
            "profile": groups["profile"],
            "paired_55": groups["paired_55"],
            "exposure": groups["exposures"],
            "combined": groups["q4_both_widths"],
            "future_input": active,
            "prospective_shapes": len(design["isolated_candidates"]),
            "matched_contrasts": len(design["contrasts"]),
            "witness": {k: data["controlled_states"][-1] for k, data in panels.items()},
            "elapsed_device_ns": None,
            "ttft": None,
            "end_to_end_gain": None,
            "forecast_uses_runtime": False,
            "new_gpu_actions": 0,
            "cost_check": PINS["account422.json"],
        },
        "episodes": [
            {
                "question": "can_scale_broadcast_preserve_every_rounded_factor",
                "host": jobs["projections"]["expected"],
                "evidence": PINS[TRIAL],
                "hardware_answer": None,
            },
            {
                "question": "which_shapes_are_exposed_in_the_35B_trace",
                "evidence": PINS["exposure437.json"],
                "intervention": False,
                "runtime_answer": None,
            },
            {
                "question": "can_two_slabs_fit_with_ordered_reads",
                "evidence": PINS["next438.json"],
                "eligible_offline_parent": active,
                "hardware_answer": None,
            },
        ],
        "avoid": [
            "static_benefit_as_elapsed_gain",
            "assuming_one_width_covers_all",
            "timing_unverified_shuffles",
            "unfenced_buffer_reuse",
            "repeating_the_same_compilation",
            "inheriting_device_authorization",
        ],
        "unresolved": list(
            dict.fromkeys(
                [
                    *parent["unresolved"],
                    "dynamic_shuffle_cost",
                    "physical_collective_visibility",
                    "new_width_support",
                    "device_eligibility_and_throughput",
                ]
            )
        ),
        "required": "replay_selected_parent_and_check_both_issue_and_completion_before_new_experiment",
        **p.plan.DENY,
    }


def remember(store, folder, *, checkpoint, lesson):
    return paired.remember(
        sys.modules[__name__], store, folder, checkpoint=checkpoint, lesson=lesson
    )
