"""Disjoint CPU paths, frozen duration forecasts and explicit negative controls."""

import sys

from ironmule import arrival_plan
from ironmule._experience_store import encode, sha

from . import dream_group_record as paired
from . import dream_offline_record as journal
from . import dream_offset_score as evaluation
from . import dream_ownership396_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "369095401d37fa47629f0a6d46dbc34821c5250d4c25d195ba46d36064dc5c8c"
NAME = "offset402"
FROM = "ownership396"
PREDECESSOR = "lesson396.json"
PRIOR_TRIAL = "attest390.json"
TRIAL = "attest399.json"
MODULES = (
    "offset402_memory",
    "offset_archive",
    "offset_check",
    "offset_ledger",
    "offset_forecast",
    "offset_study",
    "offset_score",
    "group_record",
    "recall",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "account347.json": "68b63a5bc0022b253f1ac73b2efb2a9fb154d909127e06396cf28792abe0fcc0",
    "account384.json": "fe5cc8e868336a747c18b6f55c35cd266a31342d5fe17727ffa4320e97cc0758",
    "attest399.json": "1c80a2d940c9f95850f283a1822392bcb85192f4f809c658bb92752424c9cdb4",
    "attest400.json": "cce101cfb7ff024139f360f13a212518b24745d97aacc2ecaa21f1e72ae0528d",
    "cli401.py": "ccaba3c94103a1394bc53a108683d514bb446695fa2271cd0c51a2d156377a2c",
    "committed400.json": "8cc2ce5b94bf44585ec00b93a23e38c183c9eccc93cc36867777d218b3b2ef90",
    "common.py": "1a9ce3da17303adffaaf0b70f5c2e38c865de4786c5c37ba8532eddcb1debef7",
    "evidence399.py": "80ab79ef10acc096ee00c42cfde9ec2ffb6043f794dd527af77435a04d5ac2b7",
    "evidence400.py": "9146a20f4cd24e97342f50785ad2691bfa96c837a0a1287c605ae218bca47d1f",
    "forecast400.json": "4f4a2e09bdc0bf1a32748b24dbfcc9b6f3012bc975ec4c11960a8ef5457bfcc0",
    "freeze400.py": "054a19e2f155843f92bb3414dccac00684f155e63b28cda4b5e0402108902b8e",
    "gate397.py": "7e2eec61793f1a689c9f9c3e9e1afc60110af503f324d04dc98c7e39af676151",
    "idea397.md": "8890a081cb2caf8abbeed41bae980fd003c1bee170026d6872cad9b9a4256540",
    "interface401.json": "d9a10dd37a662f65a4ea37d652b3d2d0da918e6361f40469bad2f22f86854271",
    "launch397.py": "f157e77b7d53e8ddeef318fbbf5eb9704c7298be6adc6444e6816d735f214f26",
    "lesson396.json": "8a1c5341538848abbcec7b4e245b5df364381cd1be0d5005a5aab364559af11a",
    "lint401.json": "233d76978bcdcb9d6ca1b72d422f6da8e9167eda504cc9fc0d6e2136962b1465",
    "monitor398.z": "e8f1757a3d012dec4702ad21fcad1ec30df3a6a1674e9928d0886f3294cc7835",
    "mutate399.json": "463db3b985cc6e656c1e4637ff3cd4981850e2c605bf45969bc34c5dc135a3e4",
    "mutate399.py": "3563073c8f9ce7a2b3c2db27f5868ca3b1ed53af74676c7b96544352c8827757",
    "plan397.py": "9c979050727cbff4692769d09d31a39f4cc862b8e9789e0b59c414ec28800b81",
    "plan398.json": "96599e9bf0e90d013f42c8899c3f641d6315cd0e6d7d1c63fd918b79a7b0b097",
    "pre399.md": "44d340a51e1c01b75bb8b8687659b691acc5a769fb2b2c8a1986c08dd19b2e5b",
    "pre400.md": "85e663295e4127324ce7deacfb574ca3cbea622e0f292368ea43ef711eeb912a",
    "precommit399.json": "1dc63a090882be5ce350ca033888e19bbde5f34c7292f7043a77c8e6a76ef8d0",
    "profile401.json": "c8f8018cbd22d94d0607dbfcf1729c2480fb839947644209dfd039f4b70f591f",
    "qualified398.json": "a7bec43859995dd2da4ffcf0b9d0cb05a5dd02b771df45b331c928f23731613d",
    "receipts398.json": "5e2b9a4966dc62f1fd4b06d6ffef5f2a2c5b2c31bf53a63ddd110e4971f6af48",
    "record397.py": "9a949c82873e25beac653fb7d210a19b249c60c776054988f4e34e1516880bd5",
    "restored397.json": "6f49d9b367dd7e9c19da4808792a4bdf5f6c5cd2636bb750cab13d0d2ff9f239",
    "series399.z": "9f2ed30051f59e7c24121a81deca46c25370323897c2d73de6a1327f84c0028a",
    "series400.z": "d489c462ba8c4db68a451becb59498d955d98f88bc2f976805057608b042b16a",
    "stage397.py": "f299316b57aae36d9cf8d38881e9208b78988391eaecc19a8a7500e24cc2b4ca",
    "staged397.json": "9b5e2f21830798c5ebf200bb5d9aab6546a38fdc32fac9c5103d6606df732d6e",
    "time397.sh": "2310cfba78eed3de8a8a7e7f1f42579465db4a5829b1ba0d68302c6e62f8f76b",
    "wave336-checked-0.z": "6335d4d1fea934c4ac25d84f2c6482b6680b8358ec7a4a88d59f2db00334117e",
    "wave336-checked-1.z": "f88da9dbb0e324bc1e1cb44828e051a25c48b075098e60cfa8e820833d7da454",
    "wave336-checked-2.z": "6d8a6e42a918c180b0503eff4ed3280fec86fa43bb8267b2db09a262ecf01f58",
    "wave336-checked-3.z": "d0d4da9a022dac12571b6f10d74f68d0114f46097a4659f04005870e05e4e7aa",
    "wave336-checked-4.z": "d94a60e612f17b3e284861238101ea82f221ab852b3173da2f4c424deba2827d",
    "wave336-parent-0.z": "6ae737fb0c48179833c9a1e868ce814644b84a900c43a2271fe4ab7568639baa",
    "wave336-parent-1.z": "e209b9f3ba01987e8c091ba0b020ebb4b8b739a5f5ac842216e29973108523c9",
    "wave336-parent-2.z": "ad7d99e6ed4a2a15c29cd94ec753031c0546c202dd4415db3befca8ab2688ceb",
    "wave336-parent-3.z": "b8655a6b34c5acfc71535437e12fe418adafa378a37fc8f88f949e11a1469810",
    "wave336-parent-4.z": "a1aac9971a916a937d82da3f88f337d686df6fbca62352cbc0659c462524ea2f",
    "wave336-stock-0.z": "53c6a9a381e29d35e1581aca4d3f7c0ced8fbdd7cc4d7c0af56501f56c2adf37",
    "wave336-stock-1.z": "897239fa4f1a849c24f9677a328020e7e8c95b8729061f5199400773165691e9",
    "wave336-stock-2.z": "4ebbb941fc5c9558c4b4828dfd6158dd8f33f17a9fca9e9161deb5df41243763",
    "wave336-stock-3.z": "361e5b710092c56fd959cd857636942357a86e138ff7198dd9ff58111e384f49",
    "wave336-stock-4.z": "ad30ee68b771e3c7c7b987d9c5276d6c181e8d850dd0162785cb0b64df2c86a1",
    "wave398-parent-0.z": "4a5a74028d681bbadc18aba66f48eb6cf20428c183641351b6f6b3e7f2e62042",
    "wave398-parent-1.z": "ed8df2468c4f338aa1ed1f7e06d525ee3caf32d76124e733e285bbcdd76fc416",
    "wave398-parent-10.z": "7ebb06d70674e64c902ed070798f001a7ead88318f7f16373a6a8a039ea2f1d2",
    "wave398-parent-2.z": "130c831d555e083572d1b726db6e52782c74012e955ab5878572f4ac4cf477b2",
    "wave398-parent-3.z": "f36c05c7cd1c9c457ec8b50636071d99c51cf3b0057f011c00bf955d99940d0a",
    "wave398-parent-4.z": "f3bdc11428ca0cea228d7334e365ceb4949840ac211d50639838067a04c172c7",
    "wave398-parent-5.z": "335d2a4fe706f704749f32dd8a18ef479bf3b3d2e47df7327d490e597bf999a4",
    "wave398-parent-6.z": "8ba1a99c58e6ebca4c925d2dd5d2235fb5e861d0aa9ee0cb31e80c4e2d12f395",
    "wave398-parent-7.z": "8ec33072e42ce81fdf0582621b5b6cc2c24e6d57ec199d5690af74c54b12cb2f",
    "wave398-parent-8.z": "265ec1d808a824c532bf2fae7702ac294551eb435abfe297c67ff873ea3a3c98",
    "wave398-parent-9.z": "1d949a3e613eb784725722533adf6252e5d66757cb53a1aca5aea3c5153bf744",
    "wave398-stock-0.z": "34b5824096d7b38d241b63df02c80156917d6c8a988ae5c13de870a8d83c3897",
    "wave398-stock-1.z": "b6433c3ca8c39c401293ab090239f1cadae208351019e53ee0350f1d83579352",
    "wave398-stock-10.z": "4d195035018745979348768ea84777a3ee010eaec50274eae1382a590dd56ee0",
    "wave398-stock-2.z": "f21b197b929c849a4cab389c77533d31462f4f1f29952416f101a20148a1da7e",
    "wave398-stock-3.z": "fe55736e27265b551c6f0cc71b4cb5e14be4f0afe3c0f14396ff56c7affc13af",
    "wave398-stock-4.z": "844c86a61a17a34a65b88274bd7b3f9d41b402635f09de7ada512c424aae537c",
    "wave398-stock-5.z": "b095bcf2a045aa097df6ef21877179271574288256b76a26db6aae65f57473d3",
    "wave398-stock-6.z": "bfeb55eb05b84d90feaca943b7138b6cd9bc15936ec48a0dd86a1de17c0aa805",
    "wave398-stock-7.z": "924a4551c0593a586e96ef9cc6f81daef7aab10c0683853719c943ff5416ed87",
    "wave398-stock-8.z": "b0d03ee83c79904940327770456153f7cc22f10cb25657b67b398ab0212bd8f1",
    "wave398-stock-9.z": "c59ad501371fa1857ea50c970bdd45e919a4d508e5c9d0d2938ddc55608d07b9",
    "wave398-timed-0.z": "a840b03ed685c46cba911f0aee908da04336db12d1f07e451f86c9099c5b3f35",
    "wave398-timed-1.z": "e5c282d6d57d59c2d31e1f2b8107c4e446c95421f113044640f4f6866a0cc3d2",
    "wave398-timed-10.z": "e121825f5b74cc6cd3302ca7f0d003811b35ad25e7c3109bf004fe2c08fd3fa1",
    "wave398-timed-2.z": "9a809bfc0fef94b44399fd7e49c8e16ff1061aee43f97734864f3cebc5280954",
    "wave398-timed-3.z": "7130a9dc8d1eb72c39a8848a10084ab4b86e1ecf59e1902521111df1ef28670f",
    "wave398-timed-4.z": "18710dad8cf2d83e3cc2510e74a2a3ecb3d4cd781bb1aaca6ff9ec9f6de6b317",
    "wave398-timed-5.z": "6a15c45d4b676dc058111cefe870500b20da728dee21aac364c7d5c865c5b718",
    "wave398-timed-6.z": "80a7b686bd861aa5cbe8f913751b78253b4dec1a4acbbe0cbf1588efbc817271",
    "wave398-timed-7.z": "1067194b21ce7dcd9085c8336029cb08cb55301788368c2b64fbf923487e8a46",
    "wave398-timed-8.z": "79ab0d2d7a54cc825296d0fa75e8e12aaa83ce85bd6672a9d27a71bbe0d46167",
    "wave398-timed-9.z": "949bcc28eec8d171127765e0615c94a256a087c0113dbcb51e7d7a6bf1cc9c30",
}
OTHER = {
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "ironmule/arrival_forecast.py": "cc92b38f93ca9ee741bbab9fdeda2f2a30ac629f1213c37d3e713ba534fa642a",
    "ironmule/arrival_plan.py": "60558ed010ac03ed7b21ef3f7663c2892e6f14e30ab985606f9c140c08845bb0",
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "ironmule/ggml_engine.py": "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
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
    "lab/portable_gpu/dream_envelope334.py": "9a0b12935ef0fcb1de0e7bd9e29510682e91d9f9aa520385d92fb6b9c65b6262",
    "lab/portable_gpu/dream_expert110_profile.py": "4830bad0292b8e0abfdd3cec161aea7dcb51a3e7d480a3facc3c7ac8c45d365d",
    "lab/portable_gpu/dream_expert110_split.py": "099e0b53807e0788e08f89476498dd0ee92d084b5cfe699d8de82e950eba726c",
    "lab/portable_gpu/dream_expert110_worker.py": "cc44d4c55f9dbf8fcbc3d44c66f234368020e4f070dc16565a40f32b9944982a",
    "lab/portable_gpu/dream_expert111_build.py": "a42a739a56fc6b9bba071651526680e2ea5747ce2e9d5503b53b8b6908f0d6c1",
    "lab/portable_gpu/dream_expert111_codegen.py": "23886a935671faa56eb77e402288c6b85e1292e7ad1fffbc8319c8b1b9e78fdc",
    "lab/portable_gpu/dream_group_record.py": "5ca1daf51ffb55d09fb085908cb8a662b6f5d5ed678f06135daab43d984c8451",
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
    "lab/portable_gpu/dream_native_cpu.py": "009ef0e9e48626208aafc93d53ca5a24cf526268f8f9898301a2c1915e75a3de",
    "lab/portable_gpu/dream_offset_archive.py": "e85c9d5e33ed95ebba0f342f7e7db870fb2ab21dad1550854f75dd9f3013094d",
    "lab/portable_gpu/dream_offset_check.py": "7c2a3cf5b435436013ac6790351c4845fb94e9ff39a3024d701b146ad8be5b1a",
    "lab/portable_gpu/dream_offset_forecast.py": "0cbfdd383f327d1cac972887f2196a0b2681bbb5803c02652d97f6d765ee735f",
    "lab/portable_gpu/dream_offset_ledger.py": "d1faba94ba6678c52f5ad379b0e54cfb8b3eaa986e3947133cbf52fac9ecdd52",
    "lab/portable_gpu/dream_offset_score.py": "450497317a67647df393a7f37b8a87265326363d7404d1865289e50c7a2c0f71",
    "lab/portable_gpu/dream_offset_study.py": "bfb8d55be1e3fe4d791c5c45c8b09b5a202130df6e5478969e3be6db142e0208",
    "lab/portable_gpu/dream_offset_trace.py": "acce96859a3a164bd53c192ea488a405ed1b891c534e05f3225aed9bce4892c3",
    "lab/portable_gpu/dream_offset_worker.py": "830ccefc4d5501b951e1f797f7bdbd533ea2cf5bb10dbf34799652dc402ed487",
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
    "lab/portable_gpu/dream_prompt_path.py": "45ba449c455d647595636b7acb19f9f3bcf3bdd83eb7e0aeaada79ac8455d851",
    "lab/portable_gpu/dream_reap115.py": "4744903939918a0414335b27bca7c62046eb0f89177a1f4c1d57c4bf1f8a0f2a",
    "lab/portable_gpu/dream_recall.py": "875f9975bc5f9ec08bc7b5c58beb8353dc7ee385fa96cf7c86d5317e08685a62",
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
unpack = evaluation.fore.history.unpack


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def _profile(raw):
    frozen = load(raw, "forecast400")
    data = raw["profile401.json"]
    need(
        data
        == arrival_plan.export(
            frozen["samples"], evaluation.fore.HARDWARE, evaluation.fore.ENGINE
        ),
        "different cold profile",
    )
    checks = load(raw, "interface401")
    proof = sha(data)
    expected = []
    for i, choices in enumerate(frozen["targets"]):
        sizes, n, ms, _ = evaluation.audit.CASES[i]
        spec = ",".join(map(str, sizes[:n])) + (
            "+" + ",".join(map(str, sizes[n:])) if ms else ""
        )
        result = arrival_plan.report(data, proof, spec, ms or None)
        chosen = choices["selected"]
        same([v["ttft_ns"] for v in result["requests"]], chosen["first"])
        same([v["end_ns"] for v in result["requests"]], chosen["finish"])
        same([v["predicted_ns"] for v in result["calls"]], chosen["calls"])
        same(result["predicted_end_ns"], chosen["work"])
        need(
            result["estimated_only"]
            and not any(
                result[k]
                for k in (
                    "activation_allowed",
                    "launch_allowed",
                    "g2",
                    "hardware_transfer",
                    "measurement",
                )
            ),
            "prediction granted authority",
        )
        expected.append(sha(encode(result)))
    same(checks["replays"], expected)
    steps = checks["checks"]
    same([v["exit"] for v in steps], [0] * 4 + [2] * 8)
    need(
        checks["input_sha256"] == proof
        and len(expected) == 20
        and len({v["case"] for v in steps}) == 12
        and all(evaluation.audit.check.number(v["clock_ns"]) for v in steps)
        and not any(
            checks[k] for k in ("measurement", "stored", "g2", "activation_allowed")
        ),
        "missing CLI controls",
    )
    return proof


def reconcile(raw):
    earlier = journal.origin(sys.modules[__name__], raw)
    prior_status = load(raw, "restored397")
    need(
        prior_status["lesson"] == PARENT
        and prior_status["entries"] == 367
        and prior_status["artifacts"] == 2152
        and prior_status["count"] == 205
        and prior_status["identity"]
        and not prior_status["launch"],
        "unverified journal",
    )
    need(
        PINS["account384.json"] == prior.PINS["account384.json"]
        and PINS["account347.json"] == prior.PINS["account347.json"],
        "different budget receipt",
    )
    plan = load(raw, "plan398")
    need(
        PINS["plan398.json"] == evaluation.study.PLAN
        and plan["sources"]["dream_offset_trace.py"]
        == load(raw, "staged397")["lab/portable_gpu/dream_offset_trace.py"]
        and plan["inputs"]["record397.py"] == PINS["record397.py"],
        "different protected worker",
    )
    findings, series = evaluation.study.analyze(raw)
    same(findings, load(raw, "attest399"))
    same(series, unpack(raw["series399.z"]))
    errors, detail = evaluation.score(raw)
    same(errors, load(raw, "attest400"))
    same(detail, unpack(raw["series400.z"]))
    tests = load(raw, "mutate399")
    faults = tests["rejected"]
    need(
        tests["observed"] == sum(faults.values()) == 2275
        and faults["wrong_valid_array"] == faults["wrong_valid_sequence"] == 120
        and faults["backdated_ready"] == 36
        and faults["wrong_arm"] == 114
        and faults["different_device"] == 33
        and not tests["adopt"]
        and not tests["measured"],
        "missing fault injection",
    )
    need(
        all(not any(item["rights"].values()) for item in (findings, errors))
        and errors["forward"] == findings["paths"] == 936
        and not errors["trained_on_sham"]
        and not errors["hardware_transfer"]
        and not errors["causal_mechanism_established"],
        "invalid lesson",
    )
    return earlier, findings, errors, _profile(raw), tests["observed"]


def diagnose(results):
    parent, report, errors, profile, refused = results
    observed = report["identical"]
    return {
        "identity": sha(encode(INPUTS)),
        "prior": PARENT,
        "trial": PINS[TRIAL],
        "metric_deltas": PINS[TRIAL],
        "level": "observation",
        "advisory_only": True,
        "measurement_qualified": False,
        "max_proposals": 0,
        "next": "pause",
        "isolated_only": True,
        "device_execution": False,
        "training_labels": 0,
        "production_training_labels": 0,
        "forecast_fit_calls": errors["calls"],
        "cause_confirmed": False,
        "usd": 0,
        "report": {
            "identity": evaluation.fore.DEVICE,
            "hardware": evaluation.fore.HARDWARE,
            "engine": evaluation.fore.ENGINE,
            "scope": report["scope"],
            "paths": report["paths"],
            "positions": report["positions"],
            "calls": report["calls"],
            "jobs_per_position": report["paths"] // 6,
            "tokens": report["tokens"],
            "mutations": refused,
            "total_ns": report["total_ns"],
            "wall": report["wall"],
            "resources": report["resources"],
            "controls": 2,
            "orders": 2,
            "new_gpu_actions": 0,
            "account": PINS["account384.json"],
            "false_signals": observed,
            "profiles": profile,
            "timing_advantage": errors["timing_advantage"],
            "classification_advantage": errors["classification_advantage"],
        },
        "episodes": [
            {
                "question": "which_earlier_calls_delay_admission",
                "code": PINS["plan398.json"],
                "task": PINS["pre399.md"],
                "trace": PINS["series399.z"],
                "matched": report["matches"],
                "counterexperiment": "unchanged_code_both_orders",
                "negative_control_only": True,
                "action": "retain_measurement_uncertainty_no_acceptance_from_placebos",
            },
            {
                "question": "can_prior_cpu_calls_predict_new_wave_latency",
                "prediction": PINS["forecast400.json"],
                "signed_errors": PINS["series400.z"],
                "score": PINS["attest400.json"],
                "initial": PINS["committed400.json"],
                "method": errors["fit"],
                "reopened": PINS["interface401.json"],
                "offline_only": True,
            },
        ],
        "avoid": [
            "propose_a_placebo",
            "discard_negative_results",
            "train_on_the_holdout",
            "change_order_without_a_fresh_intervention",
            "reuse_a_different_device_profile",
        ],
        "unresolved": list(
            dict.fromkeys(
                [
                    *parent["unresolved"],
                    "arrival_scheduling_causality",
                    "earlier_work_transfer_between_devices",
                ]
            )
        ),
        "required": "new_hypothesis_separate_engine_and_hardware_qualification",
        **p.plan.DENY,
    }


def remember(store, folder, *, checkpoint, lesson):
    return paired.remember(
        sys.modules[__name__], store, folder, checkpoint=checkpoint, lesson=lesson
    )
