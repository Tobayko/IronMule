"""Rebuild two isolated Q8 studies and frozen response curves, entirely offline."""

import json
import sys

from ironmule._experience_store import encode, sha

from . import dream_group_record as paired
from . import dream_joint359_memory as prior
from . import dream_offline_record as journal
from . import dream_slab_archive as archive
from . import dream_slab_curve as curve
from . import dream_slab_learn as contest
from . import dream_slab_study as study
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "ea7e253a64f6998ba1839972398e8ec18ad1d63310912a9bb0619bf4d418dbd4"
NAME = "slab366"
FROM = "joint359"
PREDECESSOR = "lesson359.json"
PRIOR_TRIAL = "attest356.json"
TRIAL = "attest363.json"
MODULES = (
    "slab366_memory",
    "slab_archive",
    "slab_verify",
    "slab_study",
    "slab_learn",
    "slab_curve",
    "recall",
    "group_record",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "account347.json": "68b63a5bc0022b253f1ac73b2efb2a9fb154d909127e06396cf28792abe0fcc0",
    "acquisitions362.z": "d0fe0f27f566c145ccdb226a5c04ca4e6c5f5e7988ebdd1b90e4d726bcee8f35",
    "attest361.json": "b70d94ab641c080a2e958f60f1578a0a2a6345509875a0134c38daec11ce1982",
    "attest363.json": "2ac11186d86cbdd57d26bcc6e2478091b32f176bba85d41387ef35f801f1674f",
    "attest364.json": "3767e7992f16ba95030cd7e5669caa417cadd8fb9edee15af60241d2dda59c26",
    "attest365.json": "11a6c99005b0e50ccd2075ac3a52a18cdc5035ebce6b5b890cb9e36757065a2f",
    "build360-checked.json": "0809d786c3d7dcf42e8a052732b69c2e05207ffd686a363a101bffb823a9a72b",
    "build360-checked.monitor": "1cb641e1f6c91eed664560702369c2f459a8e16dd93fbb1b41f92d3ca1bf7a55",
    "build360-release.json": "4691d6fd3870d076003d110b69a96d17fb8eeb8cae47b72ff19c765e3356f361",
    "build360-release.monitor": "ed7c53831a3ad85235af7b29f43ad811b89e4f35c9a4fa3f380a144e6338ee30",
    "build360.py": "6da1018c90c1409c1c5250459c2191ceed4c77ce441b57c351773da7261e59c2",
    "check360.py": "50c63d41650b1a44a02fd8222b1ef52290efd51ab6226faca7540f505ffdff12",
    "curve360.json": "d632429345686460a664f3a2cfebdacf476cdcaff2ec633018e0982fd5b8be85",
    "curve362.json": "0fd7a2b26e1bd358dd3ddac67c98e18506583e38b2b833ab9f1245b610ca9792",
    "curve365.py": "9505af77e19f41e6a9c68cb28ab903c7182895d1a68f64e5c6c2d39e742df472",
    "frozen362.json": "c50570d898c8e7691adbd956ec87c3814b2f8e346368995866f1bfb0a1a1f99f",
    "gate360.py": "3c5ef711f26c7969164ed319d137294708c60ad701c4f41cfd2f06a1ff7cbe5d",
    "launch360.py": "db8f705845ffdc2c52f2ec0177c3ead4e4a3b5d1b147f2fcdbd433a78620c65f",
    "lesson359.json": "23d00d805c263e8305aa3b9cbef75de3a8b2c4f2dc66c34119b8571082a508cc",
    "monitor361.z": "48fb159ffc619f979435eed90e6c4e2f1cb03cf23665b3a55d57ef1d3600a3aa",
    "monitor363.z": "1397ae59ae4c08031da191726852210f7012d3d6806a5b9efc46453cb9572d24",
    "mutate361.json": "f20eb36c873b3693fe6d50cd9ccb6a194dcf5af991d4ba0b1466cde1441d1550",
    "mutate363.json": "f20eb36c873b3693fe6d50cd9ccb6a194dcf5af991d4ba0b1466cde1441d1550",
    "paths364.z": "8a445de1ba3438cdbb6270e6cc90807e69c2fc83c4ac719e783500f9107f0864",
    "paths365.z": "0d3fcc3d7161f717d8fee2cf320305512b31b4cfb5944be38a62aa95121dd668",
    "plan360.py": "6353dcc6327f3890d703044e2638a35010eabc64027b793ea45afddf8b5a29b1",
    "plan361.json": "3e7d1d6ece6abbb8b1c929ac16d4f4c8069df6e69283a349bfb466f60ffa2e46",
    "plan363.json": "9f0528e19d1e6dd58fb3b76f7ad2d57acf5eecc0a34d0d238458f25a5fdf66f7",
    "pre360.md": "7f2d1eafa5b0504dcfd4b9d335b310f68d2ee2185d09867ddf1fbe4f0502ee5b",
    "pre365.md": "db9854ecc73fbc04c8689d72c7ca27abe801cd20401110f571627284715369f5",
    "prediction362.json": "434f80a635d985258665614040dd684f83c999e026101418b470413e5e733939",
    "prepare360.py": "f2e4d4774f7aec4c636a1ab78edb4eb11e8ba9f2847df0f19025b1d74b6147c1",
    "programs360.json": "81f3fcdb705330fdabfe7dcb35989cfc8ac041ad94e55bf4b0a4aaac4d6809e8",
    "qualified361.json": "5dc70ab02477e80d285809757d44e0229c6f98ef5e431fae90921efbde668f33",
    "qualified363.json": "ed2eea97e922227c7032671813233cc526225250cfa770ea9a30d283de2cb216",
    "receipt365.json": "c3f09a5dd79a233a525372ea86ac8aee0034ec7269dcaa77d9a72a6d9efefa50",
    "receipts361.json": "7c28c597e7f1faf0dd883424982efb74156561c6f74f3e570e4b06d735bf550d",
    "receipts363.json": "cf55dfe6ab5965fe888116929c346ad9cc4de2b9f519f6950fedf38b018eecd5",
    "record360.py": "0e55ef473bf994597d9469ea4d5f5d6d2f135ca1cbcc112376d9de66cf515507",
    "restored360.json": "008a58056fb80af7fd586f146fbaa3874da4a3b72f6c40ce743849b4158a5110",
    "route343.json": "f7343a857fb5954d8cf97a4da5efa3362fab7663b3cc401da1746ac08c6e7a6a",
    "score360.py": "db7889081d982a1d6a49b8ef6f7c1c801170cd6b7c50fcfd82c08547e7efb8ca",
    "scores342.json": "5995f7acde8ad318255fc74441c53c32e7ad1532626c84eec51291d5abd28b3e",
    "series361.z": "a8464378b89e693f8f29c242e6c3ccfdc560a07ade2dc0fc35b8b5e3fc99f0dd",
    "series363.z": "e547e78a1316e820dcb33f8efe1f6647d5c8853ee0458804d3a5c1edd6a8b880",
    "source360.json": "3455e182068a9998181969298f607c18e2d9b62cbc483370e2982a8408770e2c",
    "staged360.json": "9cfb11c8d87f7878f39abeb686dcbd75684524148a1991a350cef08534a55812",
    "state362.json": "d9937476298bf71a78b80aea5fe05f13404a279fc7755977f1870a94ec6ca0bd",
    "time360.sh": "9b01f480253676bedd25b73153c565044b0eb68f80c94352e93877f8a0c63e8d",
    "wave340-stock-0.z": "effa9e98e2030d36347ca551f05181d7d6b97fd9e31b707519cb53c6eb851543",
    "wave340-stock-1.z": "8a541b5892f0d313f5ace98e603593fa05faeaaa6c3437762abd9937718ec146",
    "wave342-stock-0.z": "502108ba719e9a42c69e6cd83c84fa190633079232f4bfc6df7b4aeff87be69a",
    "wave342-stock-1.z": "862328a690b38d333a6301de68ae1e0ef4ef5e561a5c0c927b2f1e3ad4699f99",
    "wave345-stock-0.z": "5988cfc791607dc3aa1f0dc9e02eb71b9f9153539d82b6274e7df20f627f1a84",
    "wave345-stock-1.z": "8a3266b662761194e19ac50c92ca2cddc2651d8d040535c01d9f27bdc7bfdb72",
    "wave345-stock-2.z": "47e17a9b066b6033244d7727fb5bfdb60b8c9cf948e5690b202c1ae2d1431d8d",
    "wave345-stock-3.z": "90d53090507a5969a449bc06e07d2dc7c407af3a8144a2bf6b409d354af091eb",
    "wave345-stock-4.z": "553147bcccc15f59d33712050351a9c2ef9ea9f1eb9f4b73a586834c98c9a9b2",
    "wave345-stock-5.z": "ee367e5d92183b432f179260b94682660573719b3c7ae75d1202f2243638a3cf",
    "wave348-stock-0.z": "c7a563b4f78a1fb2f83e925d37a2efbb0766f20aa06e0d36ff7b59e90acea024",
    "wave348-stock-1.z": "c03ee7b88a2ba34b5c6fdbc0ad95ffb16b6de5f0761efd386fff7f9484c679d2",
    "wave348-stock-2.z": "28f086dbc325d6f5f18cee7f917bd1f878aa1e568654ce37d539f69c3213ffe1",
    "wave348-stock-3.z": "f3f6ec3ff8dc6dc13952e7680d9180e39ec068f6482ddeac246285179f5a3342",
    "wave352-stock-0.z": "91f03328354c13a029412c444ca276826f6c832273d79fd85db38083ab06ba79",
    "wave352-stock-1.z": "56bc5ed476033185930355586f767c4568fd5eb2895dd35b218d283af20708a7",
    "wave355-stock-0.z": "2922116c0bc7b71873eedb27908b399c23f02d860a409217454b1929633986ca",
    "wave355-stock-1.z": "43b3c68853a91d01821e6595eee03d4a2f4fb7cfd78127933b928b81f45f26ef",
    "wave355-stock-2.z": "4f2a218bf6b6e2c5f543d0757bc7ea7cf686458e5aafc375b2712c75499a4c27",
    "wave355-stock-3.z": "c8cc0bedf70726bc629317a675ff6e8643e8adb93ac8e26a23d28cd03c1d055d",
    "wave355-stock-4.z": "eef4da079c131633261deefd95beae791c750aaabe646d1d65855fc1df41b906",
    "wave355-stock-5.z": "2befa02e96529e5678cb156001ef28300e529a5f410c036a94f40e53e0ad6733",
    "wave361-checked-0.z": "f4ee37e9a0f589924f3be00c0151fae4f5f4d1a931dff0c8b4ad5aeebf11f053",
    "wave361-checked-1.z": "f20ef168c7b1f3ac25254aa7a4347c27afd047d9adc8c8af86d4919f17c34e81",
    "wave361-checked-2.z": "47339eae1421df9eafbfaacc17edfd3552140c830808038d4f12283780879166",
    "wave361-checked-3.z": "978ff586a9834c37aad500498317021defd8ccd62558125a4f55424de32c4b49",
    "wave361-exact-0.z": "967700a946f4a8ac0d052e86e5767c8aebd59c22df35c306785ad932f9f19ec2",
    "wave361-exact-1.z": "f11111445c41eb24b85c38aefced36836f54600a69c2cfe94b79c0ddd81dc540",
    "wave361-exact-2.z": "794884de4c50df1c742fdac255a5d70be5cdbcf4e64759cf3abc2486f1f9dbb3",
    "wave361-exact-3.z": "0d30fd7c63982bd6a308eff27094692b6c91d7ec2383187bc6db055ca1445fba",
    "wave361-parent-0.z": "7a8e5ad4c0491ea3ee4f528a7d1d71de2bf012f3b1bab99b836f89dacd49721a",
    "wave361-parent-1.z": "e8b462bacccbd5390c4e893879454083cd51d4efde0dc104a58df06f181d239b",
    "wave361-parent-2.z": "985f00c480c3c91fe34b294342d83c191801c1e362dd29c0b778294eda3ae42d",
    "wave361-parent-3.z": "eca14e0c47ea61fce5aea7f452e31f81cf77523ae659413569733189acdb01c5",
    "wave361-stock-0.z": "4be1546c4aaf20a632467f5b76945eb0fa655dfe878309ecd33e17b428d5ec6b",
    "wave361-stock-1.z": "4ef77de39a6343557f774ceb9ae0e13875ea2e7fd3b565d6b56760b15916d53b",
    "wave361-stock-2.z": "151a541745e94e3a9000c702a82af24ec503431c170762c06b27173c4f8fa7be",
    "wave361-stock-3.z": "9863619dd651859d164d8a62b9bba0f7744b34fd5095c8c27122088c0c1eb042",
    "wave361-timed-0.z": "9074952de855d82e2a0218aad0b6f3be031f4e2d25c693d359e83ae98753a2bf",
    "wave361-timed-1.z": "6faca9fe7ad8a0c5d1814b24b38b920f6378e3dbf700de9a70634cec3b2af35e",
    "wave361-timed-2.z": "90715e339ce0dc87629cf0d5072d74a587ee0ccb7afb48b5459862be1df4dcf3",
    "wave361-timed-3.z": "a593ae7f157088fb9559aa0322368b64833262da156b7353adf1ac3cd9d5fce7",
    "wave363-checked-4.z": "67596b6e7e541bb571e433512ef6226fda55e8a8aed4b103f6739814c0be2d0c",
    "wave363-checked-5.z": "e6a4554c4a1ae0e265d3985d78824b82fa977baf9c33219c4917d7f092e5320d",
    "wave363-checked-6.z": "64031643c6e3fc9061fa325dc72ce26504d64f4ef0c44d970a493043831f6c9d",
    "wave363-checked-7.z": "504b5616cd205151b68d238ad7307bb32cba048a5feb7ee94850cf3ab167ad6e",
    "wave363-exact-4.z": "bee07cb3d1427c33da1ddb0b052fcac5b24a9d449cb66428d545efda87d321fa",
    "wave363-exact-5.z": "c4d6b7f6fd867d30e2fa9499d8f237de48581ce67d0bc57ac463e74375e4a006",
    "wave363-exact-6.z": "2b872b9c964307621a9755feb09476ecd3298475c8e1513c2f29b04d8a4c9a76",
    "wave363-exact-7.z": "7b11896130a38eda99cb81f28bfcb0cde779ec3d7cf2cba42540592e24c396e3",
    "wave363-parent-4.z": "f445e13bcbded08b5ed9b389361ce6f1bc0151a2c6713b8c81a5689ec5145c1f",
    "wave363-parent-5.z": "b6bc16ec10f2c82aded26b22552becf8f177cbce0fa22df9cac41ef349cbb865",
    "wave363-parent-6.z": "0a7d594a988e3fcc21ba30ca5c61194dcb7f226d27c677901126072234c41185",
    "wave363-parent-7.z": "da02c8d607fe62aeeab426e73750faf32bee93893d345a9099dbb7bce0d159bc",
    "wave363-stock-4.z": "8fd3e9b33940cb7d674b17016382eec4f8e350ef689672f386819bf4c4c39d27",
    "wave363-stock-5.z": "06d6fee55a7364f2ce2a5b01bc6b1b748ce0f69bc82225fd8c11cc2910f50810",
    "wave363-stock-6.z": "53ddcfcb4817388fff0fc209386354817a4b6d647bdba993ce7090f2f1fc69c1",
    "wave363-stock-7.z": "59598185b11b15a0de535e73c742e7cf7045b11ee707c705f0cbd59241a5c209",
    "wave363-timed-4.z": "55ae23ea89c0041f1bd6ebb02b0eb9eb9e33c247a0c5f74131368e7b2e50b001",
    "wave363-timed-5.z": "3a808fd2fc8999003045d30484ba93d843da1d0a5522c149a1d5db04fab997fc",
    "wave363-timed-6.z": "50534ac4a3a71413b56e64619575a3a91851466ef537f1e35ead0d438544811f",
    "wave363-timed-7.z": "63fe478f2418e0a0181e3883fa217e81dc35ca03aab0656eaddc32e52417412a",
}
OTHER = {
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "ironmule/ggml_engine.py": "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
    "ironmule/trial_history.py": "245dc35fccd4dffc50af57b91b410c7ff5fcd8f52cc927c9a4cc6efadcca136b",
    "ironmule/trial_policy.py": "d48eb4e43f6ad5bff9f131026eb703b2168f997a8307c3ed5626821398f63b83",
    "lab/portable_gpu/dream_address329_memory.py": "b1fe11b01f2a254bb1776e4520eb38a27931adae47af3b294af848c1c4617c5d",
    "lab/portable_gpu/dream_ancestors333.py": "5d7393b17a0b9aade5bc27fe133b17deb7a98fa356df68a32512a9b75d54407f",
    "lab/portable_gpu/dream_census336.py": "1d665967cfc755442a4591ae15325b83795710f2d2535540c52f247008c43d43",
    "lab/portable_gpu/dream_census336_worker.py": "c8745c4006b1b4189f48108ee991c95dd9e75d93eff6011186e46d7e4e0613da",
    "lab/portable_gpu/dream_census337.py": "ca09e101fae3270aee6b42a0d31a0777243fe95ca54d73d3da40ab3d1b6d10bf",
    "lab/portable_gpu/dream_census337_archive.py": "06993b040cec5f92da4daa3d5c84581da66abcc8f742b54ed0132d73a92413ff",
    "lab/portable_gpu/dream_census337_check.py": "03401b5e99a4028415b58c6cc8d6d94bc13d547250d0d68b7ef7ecf048816047",
    "lab/portable_gpu/dream_census338.py": "a78cc5a28b389e24fa3809d9bf649e791f08bb527c1515bb2b89233a55f9a980",
    "lab/portable_gpu/dream_census339_memory.py": "125f87f591e5c98cd8003377242d77f17321756162db029b05a1e15f53346c7a",
    "lab/portable_gpu/dream_cold_archive.py": "2884e0a901722edb08f482eb594942edda33247133cde519d8d28884accc2496",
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
    "lab/portable_gpu/dream_envelope334.py": "9a0b12935ef0fcb1de0e7bd9e29510682e91d9f9aa520385d92fb6b9c65b6262",
    "lab/portable_gpu/dream_expert110_profile.py": "4830bad0292b8e0abfdd3cec161aea7dcb51a3e7d480a3facc3c7ac8c45d365d",
    "lab/portable_gpu/dream_expert110_split.py": "099e0b53807e0788e08f89476498dd0ee92d084b5cfe699d8de82e950eba726c",
    "lab/portable_gpu/dream_expert110_worker.py": "cc44d4c55f9dbf8fcbc3d44c66f234368020e4f070dc16565a40f32b9944982a",
    "lab/portable_gpu/dream_expert111_build.py": "a42a739a56fc6b9bba071651526680e2ea5747ce2e9d5503b53b8b6908f0d6c1",
    "lab/portable_gpu/dream_expert111_codegen.py": "23886a935671faa56eb77e402288c6b85e1292e7ad1fffbc8319c8b1b9e78fdc",
    "lab/portable_gpu/dream_group_record.py": "5ca1daf51ffb55d09fb085908cb8a662b6f5d5ed678f06135daab43d984c8451",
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
    "lab/portable_gpu/dream_native_cpu.py": "009ef0e9e48626208aafc93d53ca5a24cf526268f8f9898301a2c1915e75a3de",
    "lab/portable_gpu/dream_packed308.py": "123c3778a165a44dec7b757ebce8f6ed97b63eae06c88d66719e37ed30859198",
    "lab/portable_gpu/dream_reap115.py": "4744903939918a0414335b27bca7c62046eb0f89177a1f4c1d57c4bf1f8a0f2a",
    "lab/portable_gpu/dream_recall.py": "875f9975bc5f9ec08bc7b5c58beb8353dc7ee385fa96cf7c86d5317e08685a62",
    "lab/portable_gpu/dream_serving330.py": "44fb9b71615c1851a500fb79cfb43a71921551553b3af4de0c09410644f1255e",
    "lab/portable_gpu/dream_serving330_worker.py": "6292a95d21ab32cd8440c63b45e16e09ac9827864d61c1d0d10e26ca94c0711d",
    "lab/portable_gpu/dream_serving331.py": "cbce5fa7b705851861a1fce7ce98219bb0fe81cbb49531c453ef3e08933fef9b",
    "lab/portable_gpu/dream_serving331_check.py": "3f259d2c9017c90a483b1a9143c38f0b1d168d459828d280801499b852abc3c8",
    "lab/portable_gpu/dream_serving332.py": "30adf59d8faaea66219fac8113f79fd5287d5184a5da382093db459a4a003a4a",
    "lab/portable_gpu/dream_serving335_memory.py": "b8cd3215cbb8b09a6a037ab6ce87bc1ce4beb109cfc4e5e0a8812e005f7d8e08",
    "lab/portable_gpu/dream_slab_archive.py": "e47f0db7861f77b23772128fab9ad4c0b49bfd81a5ec7dd74d22a3b406a0ba1c",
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
    "tests/engine/test_dream_ancestors333.py": "c826cdd4d924a5ac4fe777fe93adafe62bfbcbc78ff2ea6cc9199752fa2e55a0",
    "tests/engine/test_dream_census337.py": "950e42a1da869617652ae0e3c7005237ea3c70563811ff13e5488f416d7e4cfe",
    "tests/engine/test_dream_dense_bound.py": "8401b9e6b369e1a2935e26f276ce17e797fb133ce8d089fda9bfab4c19d81b46",
    "tests/engine/test_dream_dense_live.py": "c41bf49e414034a30f3f98ba529529da2df64c1c4f8f882d93a949b6df341c4d",
    "tests/engine/test_dream_dense_williams.py": "c0128fed098d3f2b2ab28f5075a66c163b4a00ddf165aa03010b9345b272674c",
    "tests/engine/test_dream_joint_cpu.py": "d9dcb3a22a0bc0bacfac3cb6cc82b237705d61450833ac234f62bbd0258777ef",
    "tests/engine/test_dream_joint_floor.py": "fdc77f8ab899687ca0ca81cdb454ad8772932c5903c21b126b21be1bcc34a550",
    "tests/engine/test_dream_joint_tail_risk.py": "76ed583fc1105603590f43d651416543197216e255af124ae73fb91948e3f14e",
    "tests/engine/test_dream_serving331.py": "9234d91053dc13a456dd8903ef201f4f21d03829f90534bdee4425155f469555",
    "tests/engine/test_dream_slab.py": "7a8b2462c69bd9e0e01c145887c8a4ff66ab4e2e4cfb43c52178e4b60d806fe3",
    "tests/engine/test_dream_slab_curve.py": "a4ff91deb3ca8f67096334eb01d2479ad73284ef57144ddfb093b0db6d1b9f6d",
    "tests/engine/test_dream_sparse.py": "78fb47d576c509125be782c22f3a45ae7a3d9947f72b3d1de36ae1d3eac688d0",
    "tests/engine/test_dream_sparse_learning.py": "f37be12d4453a74311bc846d825ece9f035dc3823be1c73b05321897a02bb978",
    "tests/engine/test_dream_sparse_pressure.py": "4ca7f5d779c3530cac1483246e737b331bb6b93df76064a22e060fcfe3fd1be6",
    "tests/engine/test_trial_history.py": "f8e89cf39733a9b4db25fc48f3244b15993c7eb56fb3a0bf26347cbfbeec592d",
    "tests/engine/test_trial_policy.py": "4d16f4470163e6c4e4fb1d2512ea939181a5bd5c6493db2bcf250841722b0c77",
}
load = archive.load
same = archive.same
unpack = archive.audit.unpack


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def frozen(raw):
    saved = load(raw, "restored360")
    earlier = json.loads(raw["curve360.json"])
    first = load(raw, "plan361")
    second = load(raw, "plan363")
    lock = load(raw, "curve362")
    decision = load(raw, "frozen362")
    cost = load(raw, "receipt365")
    need(
        PINS["plan361.json"]
        == "3e7d1d6ece6abbb8b1c929ac16d4f4c8069df6e69283a349bfb466f60ffa2e46"
        and PINS["plan363.json"]
        == "9f0528e19d1e6dd58fb3b76f7ad2d57acf5eecc0a34d0d238458f25a5fdf66f7"
        and PINS["curve360.json"]
        == lock["schedule"]
        == cost["assumption"]
        == "d632429345686460a664f3a2cfebdacf476cdcaff2ec633018e0982fd5b8be85"
        and PINS["pre365.md"] == earlier["pre"]
        and not earlier["gate"]
        and PINS["curve362.json"]
        == cost["anchor"]
        == "0fd7a2b26e1bd358dd3ddac67c98e18506583e38b2b833ab9f1245b610ca9792"
        and PINS["acquisitions362.z"] == lock["compressed"]
        and PINS["prediction362.json"] == lock["history"]
        and PINS["plan363.json"] == lock["protocol"]
        and PINS["paths365.z"] == cost["paths"]
        and not lock["adopt"]
        and not cost["adopt"]
        and PINS["account347.json"] == prior.PINS["account347.json"]
        and earlier["stamp"]
        < first["stamp"]
        < load(raw, "qualified361")["stamp"]
        < decision["stamp"]
        < second["stamp"]
        < lock["start_ns"]
        < lock["end_ns"]
        < lock["stamp"]
        < unpack(raw["monitor363.z"])["wave363-stock-4"]["start"]["start"]
        < load(raw, "qualified363")["stamp"]
        < cost["start_ns"]
        < cost["end_ns"],
        "invalid prospective trace",
    )
    same(
        lock["programs"],
        {
            k: (PINS | OTHER)[k]
            for k in (
                "lab/portable_gpu/dream_slab_curve.py",
                "tests/engine/test_dream_slab_curve.py",
                "curve365.py",
            )
        },
    )
    need(
        saved["identity"]
        and not saved["launch"]
        and saved["entries"] == 359
        and saved["artifacts"] == 1725
        and saved["lesson"] == PARENT
        and saved["count"] == 235
        and saved["size"] == 82194432,
        "unknown study predecessor",
    )
    for v in (361, 363):
        note = load(raw, f"mutate{v}")
        need(
            note["observed"] == sum(note["rejected"].values()) == 969
            and not note["adopt"],
            "wrong number of fault probes",
        )


def acquisition(raw, revision, trained=None):
    q, history, values, usage = archive.evidence(
        raw, revision, PINS[f"plan{revision}.json"], True, trained=trained
    )
    same(load(raw, f"receipts{revision}"), {"criteria": q, "resources": usage})
    score, series = study.screen(values, forward=revision == 363)
    same(score, load(raw, f"attest{revision}"))
    same(series, unpack(raw[f"series{revision}.z"]))
    need(
        len(study.response(score)) == 128
        and score["windows"] == 2688
        and not score["adopt"]
        and score["measured_ns"]
        <= score["acquisition_ns"]
        < usage["process_wall_ns"] - usage["preflight_ns"],
        "incomplete acquisition",
    )
    return score, history, q["checked"], usage


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    frozen(raw)
    train, history, checked, cost = acquisition(raw, 361)
    hardware, design = archive.identities(raw)
    nomination = load(raw, "prediction362")
    need(
        nomination["hardware"] == hardware
        and nomination["design"] == design
        and load(raw, "frozen362")["stamp"] > cost["end_ns"],
        "unmatched platform or release",
    )
    test, _, valid, timed = acquisition(raw, 363, history)
    need(
        checked["weights"] == valid["weights"]
        and checked["operands"] != valid["operands"]
        and load(raw, "receipt365")["start_ns"] > timed["end_ns"],
        "unmatched operands or premature replay",
    )
    result, events = contest.replay(train, test, nomination, load(raw, "state362"))
    same(result, load(raw, "attest364"))
    same(events, unpack(raw["paths364.z"]))
    plan = unpack(raw["acquisitions362.z"])
    need(
        (plan["hardware"], plan["design"]) == (hardware, design), "wrong learning curve"
    )
    growth, records = curve.replay(train, test, plan, result)
    same(growth, load(raw, "attest365"))
    same(records, unpack(raw["paths365.z"]))
    return parent, train, test, nomination, result, growth, checked, valid, cost, timed


def diagnose(results):
    parent, train, test, choice, contest_result, learning, check, valid, cost, timed = (
        results
    )

    def observed(score):
        measurements = []
        for k in ("0", "1"):
            shape = score["shapes"][k]
            measurements.append(
                {
                    "shape": [shape["input"], shape["output"]],
                    "contrasts": shape["contrasts"],
                    "programs": {a: v["all"] for a, v in shape["programs"].items()},
                    "selection": shape["discovery"],
                }
            )
        return measurements

    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS[TRIAL],
        "level": "real_cpu_isolated_q8_layers_and_correlated_search_replay",
        "episodes": [
            {
                "observed_target": "q8_projections_prior_to_first_token",
                "observation": INPUTS["attest338.json"],
                "hypothesis": "shorter_live_range_justifies_partial_sum_traffic",
                "alternative": "reload_instead_of_spilling_partials",
                "intervention": PINS["programs360.json"],
                "code": PINS["source360.json"],
                "ablation": "continued_depth_column_materialization_pair_geometry",
                "training": PINS["series361.z"],
                "forward": PINS["series363.z"],
                "frozen_candidate": choice["nominated"],
                "observed": observed(test),
                "rejected_widths": contest_result["vetoed_cases"],
            },
            {
                "hypothesis": "use_numeric_responses_to_buy_better_next_trials",
                "training": PINS["attest361.json"],
                "forecast": PINS["prediction362.json"],
                "observed": PINS[TRIAL],
                "action_by_action": PINS["paths364.z"],
                "decision": contest_result["decision"],
                "signed_errors": PINS["paths364.z"],
            },
            {
                "hypothesis": "more_calibration_can_lower_regret_at_fixed_search_cost",
                "plan": PINS["curve362.json"],
                "comparison": PINS["attest365.json"],
                "paths": PINS["paths365.z"],
                "assumptions": PINS["pre365.md"],
            },
        ],
        "report": {
            "identity": parent["report"]["identity"],
            "hardware": choice["hardware"],
            "design": choice["design"],
            "resource": [cost, timed],
            "n_windows": train["windows"] + test["windows"],
            "operator_ns": [train["measured_ns"], test["measured_ns"]],
            "acquisition_ns": [train["acquisition_ns"], test["acquisition_ns"]],
            "operations": observed(train),
            "checks": [check, valid],
            "controls": 2,
            "orders": 2,
            "mutations": 1938,
            "selection": choice["choice"],
            "search": contest_result["pooled"],
            "forecast": choice["nominated"],
            "eligible_for_research": contest_result["separate_engine_screen"],
            "strategy": contest_result["decision"],
            "more_helped": {
                k: v[-1]["consistent"] for k, v in learning["methods"].items()
            },
        },
        "avoid": [
            "load_another_devices_state",
            "replace_a_rejected_nominee_with_a_holdout_winner",
            "train_on_v355_v363",
            "rank_using_incomplete_calls",
            "attribute_cache_hits_without_counters",
        ],
        "unresolved": list(
            dict.fromkeys(
                [*parent["unresolved"], "cache_traffic", "staggered_engine_latency"]
            )
        ),
        "training_labels": choice["labels"],
        "production_training_labels": 0,
        "measurement_qualified": False,
        "device_execution": False,
        "model_answers": None,
        "cause_confirmed": False,
        "isolated_only": True,
        "metric_deltas": PINS[TRIAL],
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "new_hypothesis_separate_engine_and_hardware_qualification",
        **p.plan.DENY,
    }


def remember(store, folder, *, checkpoint, lesson):
    return paired.remember(
        sys.modules[__name__], store, folder, checkpoint=checkpoint, lesson=lesson
    )
