"""Persist the matched partition lesson and the reduced causal study offline."""

import sys

from ironmule import partition_reduction
from ironmule._experience_store import encode, sha

from . import dream_group_record as paired
from . import dream_offline_record as journal
from . import dream_offset402_memory as prior
from . import dream_partition_repair_study as repairs
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "e6428376a6c351e6247494f772f4ec4574e5e5fc498a8670de00aa8261589600"
NAME = "partition409"
FROM = "offset402"
PREDECESSOR = "lesson402.json"
PRIOR_TRIAL = "attest399.json"
TRIAL = "attest408.json"
MODULES = (
    "partition409_memory",
    "partition_check",
    "partition_design",
    "partition_effects",
    "partition_followup",
    "partition_repair_check",
    "partition_repair_study",
    "group_record",
    "recall",
)
INPUTS = {k: (prior.PINS | prior.INPUTS)[k] for k in (*prior.INPUTS, PRIOR_TRIAL)}
PINS = {
    "account347.json": "68b63a5bc0022b253f1ac73b2efb2a9fb154d909127e06396cf28792abe0fcc0",
    "account384.json": "fe5cc8e868336a747c18b6f55c35cd266a31342d5fe17727ffa4320e97cc0758",
    "advice405.json": "4a31d29bc9bf9bcc595dacbd5f14c7e7c9542fe8253c12fa63c00b72f09478e2",
    "alter405.json": "3552af3e9e656b0325bb2dd6ad4943ac033b626e69ebe6ef52944217c89ac470",
    "alter405.py": "1d0062f8566434285c782665a88843c9a3cae9d8db578da331c272a2643dc02b",
    "alter408.json": "028b8010d8eab73b4d1e011150c19b90a5005451be1a47d7b683ded2bf817fd7",
    "alter408.py": "ec107d5b434b6595d1973d24d98846b4ffa8ed023dde406e57fa6afaac48ad05",
    "attest405.json": "83749efea4b3cb9bd3c9c3a8a5abb6f38e0f6922a81e2c39f538a16ceef0b448",
    "attest408.json": "383ff3ae9ce427caebe224f896d0bb711d6e491609276b5c245df4937a979982",
    "basis406.md": "c798a99710e9c7cec77db7c023be548505102421a34cf5678f0749dde72e8f38",
    "cli405.py": "ad4494e86cfe115242bbe411fd8c5d6b6dd92d2eec0fa25b10369ad591376b81",
    "common.py": "1a9ce3da17303adffaaf0b70f5c2e38c865de4786c5c37ba8532eddcb1debef7",
    "contrast405.json": "aef2abf91bdb767d1501d4fe0aa58d0a8d8606ce2a10c8541402bef111c09f75",
    "design403.md": "8cec1da1144c1687380bd2864e2f49c21ab3bfbc2e78ace575c42b813ce1d6ef",
    "design404.json": "7cbd6d0b126c3f8c108cfaae9c1453e3edec66079a36492ab605df579a954317",
    "evidence405.py": "da05e360342b154fb0eca25dabbfb37ff793d85c6fd556dc024cd6f33863e1e6",
    "evidence408.py": "8900fc69b2b171ba4ff53a282dc13c60bfae9ab3f284562ffdbb0aac1847209f",
    "forge406.json": "f025495bf39d3c32e7abeee1fad77f47e1b4ec647b89588b482572bf061d44d6",
    "forge406.py": "8424e570efeb0e1171ef72c4a86332fa1d540772d8496f55d941a4e1194d09e5",
    "forge406b.py": "b328f43b95ef9eefe1a1cd30d9b64b5fe0d419495f6f8d019c2d21fa308a8dbb",
    "gate406.py": "82c983bee94d4aa209daaf9d23b0705da9c9c0d061e9ee3400ba3dc5310d0d9f",
    "gate407.json": "3248753986d76866947fd83e833bc4052660fa748194e6d83c3ba456f1f2a0c4",
    "guard406.py": "cfa986d48257e05626eb45a3441c360c17ea46f494e627df8d7bd984917e959b",
    "ingest404.py": "a55409c907b39ffa06820c582426ca6b4af38aa50f178ad17a4dfee2fc3ec499",
    "interface405.json": "7bc379fbd607d46086c49a422613f0dcebd359c7629b4a641da9ef58206b1fe1",
    "launch403.py": "461570a133f33c2a99d09be0b5432f8447e59070619780280361d6e00c1a532d",
    "launch406.py": "a5b1da59a498f37ed9206bc4a01687a240a9c8eb4bda45a4b69fd38ba10d6ae4",
    "lesson402.json": "8fd9a0a3118b01923b1a7041a77dd2ef29a59e8f2a365450ad5a0683d748d109",
    "link406b.monitor": "34e57ae6696f455fe16330a2ee8266b749a2d9c0bd725f79cec222c9a7b39848",
    "linked406.json": "50800129de979e272501e024eac16ac8b47a846618bea055702f1d77a1080ddb",
    "lint405.json": "e08ff6c4bb76efe87c7fe0d506e1926607029a26b245b132a05205b1d7de5475",
    "monitor404-0.z": "80b37fa394c95fb60036f3c0ce6a863147d9fcba05ecd49b65a972ae2a157d7a",
    "monitor404-1.z": "a557c3b3aaf88349248bdaf71625f608bd5c14f923765c4b7da034d1a1a4a7f3",
    "partition404-00.z": "7902d2bb73c2e71b2f0ff537d5963d4197b141802b9b834d2340dfff2ccf11da",
    "partition404-01.z": "d33e725596ab88440757a3402b393b00118fb36159de2f2ecbd08f37c9f5d528",
    "partition404-02.z": "42cb7500c5acd14b50debc5d0754d8cd0e06c4d6f6ee4fe6b0679bbcbc9d6c87",
    "partition404-03.z": "8b3a0f3cbff7040bc1b775276d801cb977103a0f5a65bdc6eb57a20d1a1ee063",
    "partition404-04.z": "2208cb97db5bb4677698451be2ec4dfa555a145b898d183e9dadc3809aa81c06",
    "partition404-05.z": "55e0734da61ecd68fc59bfca4f5bbc6d3d1ec03ae48bf78fe69f268fe9a8bbca",
    "partition404-06.z": "2f0014f5b20c968d71f1d86ee84b675b8b626710c5f9fc39e55f26101b7adf67",
    "partition404-07.z": "e0f59f8f0caeeb18975ba973b34e725bab8c4d4b6a936808c38350e1b7a56b18",
    "partition404-08.z": "0d8a769e60243f1c85035e3c5fb57588a15aeb0f9daee5f30deab51557a655de",
    "partition404-09.z": "3f29bf1f0c772254fc40fb9eda4de5f179c56e58c335b5e798f86bb2fe2afa01",
    "partition404-10.z": "606453ab8994a19148eac525c1cfc6a16ee15d3825a480bb365741f79d6d2876",
    "partition404-11.z": "1167c4154eb3e86b18d38e426e0c1e1f6f5f05bc5d16eb900733f5135fe58eb4",
    "partition404-12.z": "ddaef9b790970441e56c9d02d528dfdf5b85d551db9c33eff94dced69e67012b",
    "partition404-13.z": "2d39d4669688aa22877c83cad2c50b2e06deeb0ade6660162cf082408d133e3a",
    "partition404-14.z": "8333d99e2efe666c8aed8125f8225255e6f2d814f634e9884560dc99d9494bb8",
    "partition404-15.z": "8bb382f59940775522a1fb0211c583d1bab834deef2ab782c2b1e8eb20b52c78",
    "partition404-16.z": "45a14c2a193a434a23f6a4d1c0b2d4700e1a8396f3962befc8bf01dc7b4be4ea",
    "partition404-17.z": "3b17f9ec1e8fe88c23c195bd4010200f7bed67dd7534c0bd582c8a643acaa1fe",
    "partition404-18.z": "d5239e3d6e1459e6caa024bd455d03828d2d94199d606a932e7dcd8ead2c3b94",
    "partition404-19.z": "bbca4f536b8ee2ef61d35e1b052c68d65a03bf9b4e86794ece9f3579acfa79c6",
    "partition404-20.z": "9283deaa19b8f7287830db2b59a166abbc810936c674ea9dc055de1a2dbbb362",
    "partition404-21.z": "037f04948f575bfb02484bcb3737614d1fa3aa0f72f1cdffbf7f4faa51748896",
    "partition404-22.z": "0412983dae63ed50e8c7daa6397a266ca4b0ea6450b539320386e51ade772215",
    "partition404-23.z": "68606dfcd09de7b2f1598ef8711bbf8fc130912de229b063ab16270ea86c243c",
    "partition404-24.z": "b6d8b1c3ffcfb13b3fa070297e1e8baa0246117e36a258b01f366cd965eb6d98",
    "partition404-25.z": "d54f81254bd6657e6ef0834d1294ae6bcb6e0d3e9c29f35ffee7bef532428a7e",
    "partition404-26.z": "28acf24fff881dc100d503da78315f8a4677f52571d77bb93c4b8cd5f19c1f48",
    "partition404-27.z": "466b36bdc908cb3433fca4aca409a8dd006736bf9d93616debc6624ef3fbb4b3",
    "partition404-28.z": "b5d5c3942849383f869b1308956e73dee95d9025f349b71f37ecd7fba9c3143b",
    "partition404-29.z": "4929cc520e58c93da66ed663caf7285616c2bc1abd2140fe1fa415dbcec4b036",
    "partition404-30.z": "15a89da251e5f3c04c1ee044312b17e1d0d8bb4d2a919994b579b764eec91458",
    "partition404-31.z": "a13b12f8491e07eaa94b1869291a6674c458907025287b02f1e8cda1e311bdf3",
    "partition404-32.z": "1c8b1136f23957999196264c56fcbae7def45599f94396625ead4739eca527ee",
    "partition404-33.z": "422455bd88b565f41bb38ccf7685cc40a2b7aac31e4445cbe4712a2944be1870",
    "partition404-34.z": "5d9c18b0a2ce673f0e142da11ec38933623b8950573019ade0adb2044a551169",
    "partition404-35.z": "bcc12e0a7441561b19f095fbb7885f340fd7e83c06842a1ab19274abba5f83cd",
    "partition404-36.z": "03d76e154b867846be59be014dfd0412c360c39566a476337836bab8dc4639e5",
    "partition404-37.z": "e8722b9eb2e1edd5337f02bc0064ed9a76211304cf153a94c02c00eb7d77ee73",
    "partition404-38.z": "363d1d59e9396354ad5815b63b4705e6adff03bb3442c412992e993cbd8f4d8a",
    "partition404-39.z": "c31ef0947e4b5aef95339489e40e23a1304760f9d6b83c1228c24ea88dfc680f",
    "plan403.py": "0cad23e056e6c7eb30d4e6e10fc7190a67a9d53e64acff930febdca5e7253feb",
    "plan407.json": "bb433d48524b9b4b6912a8d35f962070b551c7b3652f16a1409894e64d781c06",
    "process407.z": "dace0ac14b52fe2f2eb8a07c49be80afe52a1ffe5daaed350377e6bfa1c673df",
    "reader88.json": "e95dda15a29b6c67e2afaa2e7fae3b278ef03367595d4a748722cb22bdb8dcf3",
    "receipts407.json": "82f15f30f9a64eea205ba50ff89f6bf32e23ee5a11f559b83c89d9d0e6f91839",
    "record403.py": "27e47953c2cadb5ef7e335d13483fd5b13f428b7a201d082e57142e8313e6b72",
    "record406.py": "6c8723d36826adaa6234e6db2a7d69b949887adcd2477d96595b905caa92d95d",
    "record406b.py": "b9632c83d222d65c548c33ee9a32533743038bb8deeae22dd3b8309bdad20fa2",
    "remedy407-reader-0.z": "6866e6f55d30a67a27186c441ac34f56215aefc2d44dfb2d0752c599259e42b8",
    "remedy407-reader-1.z": "fd91a28cfa866f965631782c866a49d5b9ef57ea7afec139ac8d51eca485d462",
    "remedy407-reader-2.z": "b0152ec8b3cad4ec116c352e71ac86d311989b263fc340eebb7b56cab47c68cf",
    "remedy407-reader-3.z": "5a22e3ec8c7059fac323f98e5733235f8f461ceea48e2b8c0a53b0024ff143d1",
    "remedy407-reader-4.z": "dc0f4c12ad15b344335500cf699f8c634ce6004cfd4ad2213e39427ebee954c8",
    "remedy407-stock-0.z": "337e123e4540ca60c397c4648e39e35e57eed5ec12deb3e9db41564840bd0c51",
    "remedy407-stock-1.z": "397ee2c2b70e5fc2efc09865c556988c26b407b0f062df8ce853d9db0b9d5397",
    "remedy407-stock-2.z": "3ebbdbd7e1ae1d917c38c90565c846445a2e09234f0eaedbf42709596ddecde3",
    "remedy407-stock-3.z": "d0d7983153739bc7f420d5b6ec52f78dc304881b2861123bb47e79db36473199",
    "remedy407-stock-4.z": "9450b1dd1cdf59dab4af6b3636a6049cfc8d7f7ff53844b3c53f497a5030594e",
    "repair406.py": "0be6f2b138b6b902954b6cc52d4441e7cada031edad5b97a5e601197db30613f",
    "restored403.json": "87b955af5398560ce25b614a797d0972ef340703474cca5f402e67e6ffaf52b6",
    "segment405.json": "b49d7eabc49f4b52fb6fe85ce2598b5f1e8228b0da1852e8ec34daf6dadcf53f",
    "series408.z": "031fd1cc5883ddb07c7507444396a41b70d445b4ccb033f9227bfd7b889e7df1",
    "stage403.py": "c7672f7ad27aa818c90ac1f0380e1014f61d44d29863d3401739eeee7f301a9d",
    "stage406.py": "7ee256ec1fed6237b442f2b90b496e5e588f56f08ee306dd8ea2a0559ba3dadf",
    "staged403.json": "89c6bec251ab282c10b01c65e49509769a7630e834a26822ee57cfa115a33d1f",
    "staged406.json": "a6a5ad4b9a8776ceafeb8ef5109e45f4adb6e87c24bb411fd468feb90be0397d",
    "unavailable406.json": "138b38f908c5edaed30d1672b8e5fd643dbb67e1a82a81a86225987a9a406f23",
    "values404-1553b0895126d124708029969d99191a06899a0d0d5d435ff41161f3e3af5b63.z": "8fb70b23625ce0a583df3d3ea1e7b011d86f8b9fc874cd1ca86739a5ca6be8e6",
    "values404-1e9bf1f436375828772d05f3ce5e9afd13dd4680ff432c5a16b391e3916016d1.z": "2285f7d0a07e20bbd24c6ed6326be949b7997d76b7faea5143820e590b19f320",
    "values404-2682f25c2fdd261e5105ddaca4b4bd1dd11888e0b2e658aa19e93bac95e5b953.z": "990255440c446025efd29a7837dd5dad0f465b0338a550e0b42fc17bf463a67d",
    "values404-29027923f62726913c6e32d8fe5e3d34a06c1a4ccff1a156ed06bd227764f944.z": "6da68f0cadfa902639215d74ec785ccc9ff201e884b0aeebb41b354a5783ce4f",
    "values404-3fb81b6628a8de3ea2d7e872ee98f7b49426e312e8afa829b869909c491e6e57.z": "0554d0f9f88749394425c9a7d0037bffc024046fa5aa5585dd89b2b06d4b10f0",
    "values404-4113dec5c0334d12aaf3f850c1d19e7f06a595d14302288a0fb4e80c6d271d84.z": "56d40b4b6ff34d8423e70390834f5911a299f215b701e29540f43d5995266d6f",
    "values404-4e4af2513b49c19630011b6d32b7d6861c08c3cf15cc428732e1ec5107845ace.z": "22f03fd4a52ace908cbd6fc368adff25ce193cf9ba33aa4a67a112c0368cf15b",
    "values404-9374cfd90e05b11c41fb59de23c7b3c70d59a0be50d1d8238aa4dd8d96c5dbcf.z": "f379eb942f09bcbfd5d6548bcb66727367531ca14ccbfaec080ee6f77da7abd6",
    "values404-94b10fdd961e9bc29cff9f48b70f5311c0c417ceabd4790484275859d4fb6157.z": "4b720c55fbe4ce96b2911d65475a9d77e482206ccbd7643cf17f9c65293ef0df",
    "values404-a76cf8e84e03bce625285a7d60b4b1da75843b38c1583f9b715c7f0e835356ef.z": "f4dee4b963ad642791c7a25c823362c5d813bd73c685b5e7315f5d6f0de9a46a",
    "values404-bae29e496e6f9e0bf1574c97b2c689a5fb97ee9399cedba5e93e452b2f1d556a.z": "abf3b6ed2b74dbae4b277f77a92f6e526fd0e6117fab54393af10e123ae9bd98",
    "values404-bc296df4463c2f04d7c4d4bc99d4b14223562adccd33a8347cc494bd7d6b931b.z": "62c6046242598f1474e74b1f72331cd8748a4514b4593d8c12c1d1d2c47e6931",
    "values404-e7b90d55b327f5755e517a6a0194128d5fac7365c04057f435b8070149ef2395.z": "8d083fe8e3e0249cc9709c4a44c08fed9db0f72c13dfb57e4e979e31bb735e6c",
    "values404-ebf52418b3675bfc81730234bea317dd2936389b6f371695f3234ef07d6a978c.z": "c0a9988ca60837955e38f16f426803e1dc79866aaa1783f1f60b0c8cd7e0d3a1",
    "values404-f6c0c683b791bc679bd849f3d37c0e3e008fd15dbe23aa3986d6b0cab5846174.z": "309ba5e79a939a94189119869e45478e9aadfb0f0271a128b7192da387d97ce8",
    "values404-f98214192b441106eb243e554f6c3dfc12c4c9709cfdfe45d50d4549a84f1632.z": "1008056123ac81cf7f9a47369b64dd4e1d3696e1f7c5a6a7a069d5f86690465d",
    "verified405.z": "0ecf6ef4afafde147f4cf8c961b0edc827fee3d0b9102a549f12514fa9f1d197",
    "wave398-stock-2.z": "f21b197b929c849a4cab389c77533d31462f4f1f29952416f101a20148a1da7e",
    "wave398-stock-4.z": "844c86a61a17a34a65b88274bd7b3f9d41b402635f09de7ada512c424aae537c",
    "wave398-stock-6.z": "bfeb55eb05b84d90feaca943b7138b6cd9bc15936ec48a0dd86a1de17c0aa805",
    "wave398-stock-9.z": "c59ad501371fa1857ea50c970bdd45e919a4d508e5c9d0d2938ddc55608d07b9",
}
OTHER = {
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "ironmule/arrival_forecast.py": "cc92b38f93ca9ee741bbab9fdeda2f2a30ac629f1213c37d3e713ba534fa642a",
    "ironmule/arrival_plan.py": "60558ed010ac03ed7b21ef3f7663c2892e6f14e30ab985606f9c140c08845bb0",
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "ironmule/ggml_engine.py": "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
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
gate = repairs.audit.gate
unpack = gate.archive.unpack


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def _build(raw):
    record = load(raw, "linked406")
    link = record["receipt"]
    failed = load(raw, "unavailable406")
    same(
        [
            failed["exit_code"],
            failed["reason"],
            failed["produced_files"],
            failed["model_executed"],
        ],
        [1, "isolated_compiler_alias_absent", 0, False],
    )
    same(
        [
            link["status"],
            link["children"],
            link["stdout"],
            link["stderr"],
            link["monitor"],
        ],
        [
            0,
            [],
            PINS["reader88.json"],
            sha(b""),
            gate.archive._monitor(raw["link406b.monitor"].decode()),
        ],
    )
    need(
        record["end"] - record["start"] >= link["elapsed_ns"] > 0
        and PINS["record406b.py"]
        == record["build"]["monitor"]
        == "b9632c83d222d65c548c33ee9a32533743038bb8deeae22dd3b8309bdad20fa2"
        and PINS["record406.py"] == failed["source"]
        and PINS["reader88.json"]
        == record["build"]["reference"]
        == "e95dda15a29b6c67e2afaa2e7fae3b278ef03367595d4a748722cb22bdb8dcf3",
        "wrong native build",
    )
    build = load(raw, "reader88")
    same([build["stock"], build["reader"]], [gate.oracle.BINARY, repairs.audit.READER])
    same(
        record["identity"],
        {**gate.check.identity("stock")["native"], "libggml-cpu": repairs.audit.READER},
    )
    return link["elapsed_ns"]


def _reduce(raw, analysis, rows):
    payload, report, pairs = repairs.audit.link.followup(raw, rows, analysis)
    same(sha(payload), PINS["contrast405.json"])
    same(report, partition_reduction.report(raw["contrast405.json"], sha(payload)))
    same(
        load(raw, "advice405"),
        {
            "advice": report,
            "pairs": pairs,
            "contrast": sha(payload),
            "source": PINS["attest405.json"],
        },
    )
    same(load(raw, "plan407")["selected"], pairs)
    interface = load(raw, "interface405")
    same([v["exit"] for v in interface["checks"]], [0, 0] + [2] * 10)
    need(
        report["diagnosis"] == "prefill_pairing"
        and len(pairs) == 2
        and interface["result"] == sha(encode(report))
        and interface["input_sha256"] == sha(payload)
        and all(gate.check.number(v["clock_ns"]) for v in interface["checks"])
        and len({v["case"] for v in interface["checks"]}) == 12
        and not any(
            interface[k] for k in ("stored", "activation_allowed", "measurement", "g2")
        ),
        "unproven selection",
    )
    return report


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    before = load(raw, "restored403")
    need(
        before["lesson"] == PARENT
        and before["entries"] == 369
        and before["artifacts"] == 2217
        and before["count"] == 118
        and before["identity"]
        and not before["launch"]
        and PINS["account384.json"] == prior.PINS["account384.json"]
        and PINS["account347.json"] == prior.PINS["account347.json"],
        "different predecessor",
    )
    for key, pin in gate.oracle.ORIGINALS.items():
        need(prior.PINS[key] == PINS[key] == pin, "wrong original")
    build_ns = _build(raw)
    analysis, rows = repairs.audit.link.effects.analyze(raw)
    same(analysis, load(raw, "attest405"))
    same(rows, unpack(raw["verified405.z"]))
    plan = load(raw, "plan407")
    need(
        plan["stamp"]
        > max(analysis["observations"]["end_ns"], load(raw, "linked406")["end"])
        and PINS["plan407.json"] == repairs.PROTOCOL
        and PINS["design404.json"] == gate.PROTOCOL
        and PINS["record403.py"] == load(raw, "design404")["inputs"]["record403.py"],
        "different plan",
    )
    proposal = _reduce(raw, analysis, rows)
    report, detail = repairs.assess(raw)
    same(report, load(raw, "attest408"))
    same(detail, unpack(raw["series408.z"]))
    same(load(raw, "gate407")["decision"], load(raw, "receipts407")["decision"])
    mutants = []
    for name, total in (("alter405", 880), ("alter408", 3090)):
        edits = load(raw, name)
        counts = edits["rejected"]
        need(
            edits["observed"] == sum(counts.values()) == total
            and edits["measurement"] is False
            and edits["production" if name == "alter405" else "adopt"] is False,
            "missing negative controls",
        )
        mutants.append(total)
    need(
        load(raw, "alter405")["rejected"]["coherent_wrong_pick_2"] == 40
        and load(raw, "alter408")["rejected"]["unproven_workers"] == 240
        and load(raw, "alter408")["rejected"]["forced_token"] == 300,
        "incomplete output tests",
    )
    return parent, analysis, proposal, report, mutants, build_ns


def diagnose(results):
    parent, analysis, proposal, report, mutants, compile_ns = results
    observed = analysis["observations"]
    summary = report["results"]
    same(
        [
            observed["processes"],
            observed["paths"],
            observed["calls"],
            observed["unique_vectors"],
        ],
        [40, 568, 473, 16],
    )
    need(
        not any(report["rights"].values()) and not any(analysis["rights"].values()),
        "invalid conclusion",
    )
    return {
        "identity": sha(encode(INPUTS)),
        "prior": PARENT,
        "trial": PINS[TRIAL],
        "metric_deltas": PINS[TRIAL],
        "level": analysis["result"]["proof"],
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
            "hardware": proposal["binding"]["hardware"],
            "engine": proposal["binding"]["engine"],
            "scope": report["scope"],
            "problem": analysis["result"],
            "reduced": proposal["pairs"],
            "positions": observed["processes"],
            "mutations": mutants,
            "paths": observed["paths"],
            "resources": {
                "partition": observed,
                "greedy": report["resources"],
                "compile_ns": compile_ns,
            },
            "controls": 2,
            "orders": 2,
            "new_gpu_actions": 0,
            "account": PINS["account384.json"],
            "pairs": 5,
            "greedy_tokens": report["greedy_tokens"],
            "restoration": summary,
            "stock_and_serial_whole_path": [
                k for k, x in summary.items() if all(x["both"]["paths"])
            ],
            "reduced_matching_second_logits": sum(
                x["same_second_logits"] for x in report["reduction"]
            ),
        },
        "episodes": [
            {
                "question": "which_partition_changed_the_target",
                "proposal": PINS["design404.json"],
                "before": INPUTS["attest399.json"],
                "counterexperiment": "two_layouts_crossed_with_decode_and_preparation",
                "cause": analysis["result"],
                "trace": PINS["verified405.z"],
                "metrics": PINS["attest405.json"],
            },
            {
                "question": "can_two_streams_reproduce_the_changed_choice",
                "decision": PINS["advice405.json"],
                "cpu_profile": PINS["contrast405.json"],
                "scope_check": PINS["gate407.json"],
                "action": "use_only_as_a_smaller_counterexample",
            },
            {
                "question": "which_existing_cpu_intervention_restores_each_reference",
                "protocol": PINS["plan407.json"],
                "candidate": "V88_expert_and_final_router_switches",
                "predictions": "check_reference_restoration_without_forcing_continuations",
                "interactions": PINS["series408.z"],
                "measurements": PINS["attest408.json"],
                "action": "require_the_exact_predecessor_and_full_device_requalification",
            },
        ],
        "avoid": [
            "interpreting_identical_choices_as_equal_logits",
            "switching_the_reference",
            "extrapolating_four_blocks_to_full_model",
            "credit_forced_tokens",
            "retiming_rejected_changes",
        ],
        "unresolved": list(
            dict.fromkeys(
                [
                    *parent["unresolved"],
                    "full_model_partition_equivalence",
                    "hardware_transfer_of_expert_arithmetic",
                    "speed_of_numerical_recovery",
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
