"""Build one attributable Q4_K instance in a private, pinned llama.cpp tree."""
from __future__ import annotations

import fcntl
import os
import stat
from contextlib import contextmanager
from pathlib import Path

from . import expert_layout
from ._experience_store import encode, sha

# One digest per legal layout. The independent watcher needs no upstream
# checkout to reject a stale or unrelated compiled specialization.
DIGESTS = {
    (0, 1, 2): "4390a11085f72c5ab58a07a490776eae46eb0bd2ecbe66b2f94b82cf73e8270c",
    (0, 1, 3): "4236e5598cd19435457dfd1c27c45a68aa16131f0d729f7a91f4a421220603bd",
    (0, 1, 4): "4ea98451fbfbf315c5959f0fedb7049e32fb55bce65eccd21c3fa91e84ab4a9e",
    (0, 1, 5): "0be66d4e4cd68de983f5584eacfa4870ef5965b26f6caaaa9e0a9cbe5254c363",
    (0, 2, 3): "44458c034f45f9534c132fc98580891d33074a74f3e63a4eacf6046db212b9ce",
    (0, 2, 4): "0cd575c6cb6a2af40e0ebcd6c6edf3677fd0dedba2df44b0149a81567ac6f1cb",
    (0, 2, 5): "a0d44e691eb9b91508e7d372136d4abe57ed109d00e23128f2432707274d9a79",
    (0, 3, 4): "2bb7a447d8c11faf061c17d143090d2c63542ebc67500f391bb42dd827e56d4d",
    (0, 3, 5): "1bf5989d3d7e70708a39ba353c3d0fc9443043f967d59b8bc8fe7f2d66479f1d",
    (0, 4, 5): "a6c39b2538abbd96aeb71e46ddf74aadf34a4dba19ef7cfb683d16b3cddb65e7",
    (1, 2, 3): "613c71306cbf34123afc798c09e99445336810054331ce1fbffefc7927e73f8b",
    (1, 2, 4): "b0d2e37082bac5ac257a4a06a9ead9360f8af58422f9212e85c6c8b7d5ac3906",
    (1, 2, 5): "57d6b0396f6b07d347567b65857187df6d7fd270c10eef2d99d88226b8919177",
    (1, 3, 4): "3e022fad80110909ee4efdca3532952a4b9b3f83f85723829467ff139571cef8",
    (1, 3, 5): "061edbc59a09530424b5d91932c46bc39e98f7de1e52da3c418ecfc6cd0a26d5",
    (1, 4, 5): "e4dc2744058bfa2fbc4f0c6777a0de07052c9927eb30f44c4af0afbaa73f1325",
    (2, 3, 4): "cd0563a80b1de30b8c9e0e13f63b02b2ead83c71c5680bea5a67586ba3e84dba",
    (2, 3, 5): "a48db94c18dae4b9ce31a7ab3ce093aab8f34b34032652caa44cd3c11b8818d4",
    (2, 4, 5): "ad3fb7eb57e6d6a9a9cbdb80da817710f0fa43b57dfe6e4ccf794b1707e93678",
    (3, 4, 5): "55571901c0e2cfdb47ad21cc3dad7374aa938d371ccfd586fb311895c73a9d29",
}

_COUNTER = b"""
static __device__ unsigned long long im_layout_launches = 0;

extern "C" __attribute__((visibility("default"))) long long ironmule_layout_calls() {
    unsigned long long value = 0;
    if (cudaMemcpyFromSymbol(&value, im_layout_launches, sizeof(value)) != cudaSuccess ||
            value > 0x7fffffffffffffffULL) return -1;
    return static_cast<long long>(value);
}

"""
_INCREMENT = b"""                if ((blockIdx.x | blockIdx.y | blockIdx.z | threadIdx.x | threadIdx.y | threadIdx.z) == 0u) {
                    atomicAdd(&im_layout_launches, 1ULL);
                }
"""


# The short grammar limits the last strip to four columns. Its selection is
# independent of the long layout. Pin the entire resulting header for each pair.
SHORT_GRAMMAR = ((0, 1, 2), (0, 1, 3), (0, 1, 4))
SHORT_DIGESTS = {
    ((0, 1, 2), (0, 1, 2)): "44eb75c045999afe443f5af01a9f116c8bb9263c9cbb430202b8afbf6c5131e5",
    ((0, 1, 2), (0, 1, 3)): "1ed9769ee6ba5cd2166ae3869df29ed5936f40f1699597c93bbaf281f01bb2a9",
    ((0, 1, 2), (0, 1, 4)): "e63c691c175ca56ac20679a2f8c66c239046becf57a058bef944d067c3a4d2f1",
    ((0, 1, 3), (0, 1, 2)): "2cd23744cc0892415a7b8a7b82bd2ffe9d6e940e709b598ba10640acc254f9c4",
    ((0, 1, 3), (0, 1, 3)): "af6be62f352097a543a63eed092b5a2000e6d92f769fe94a93d7686cbeb11a46",
    ((0, 1, 3), (0, 1, 4)): "b5b37875c4fe5aee00a87e7f0dd4ee13242eb4a346a07a2aaac69456324ac2b4",
    ((0, 1, 4), (0, 1, 2)): "86de4a0c66f4fa3430e2b37b6b19920cc08f636f4035563148123c2ced3c0f3d",
    ((0, 1, 4), (0, 1, 3)): "82d812fd1d4e92710980ac957e291aee44cfb3491122f9dca14ad8dbe5c11412",
    ((0, 1, 4), (0, 1, 4)): "1970ee036cca35c8fc85f565dae0b7e22bbc414f8b39811f6262244dced6332b",
    ((0, 1, 5), (0, 1, 2)): "2ce5b89d9bd4249dc3c3ec41f32406346f1866759537b1a1684a624afeb41168",
    ((0, 1, 5), (0, 1, 3)): "81079d0b7ed2c93108b962fe534565b610a21c49299bc6707170edc27cfe3196",
    ((0, 1, 5), (0, 1, 4)): "faa03716f73c65fedbb1dbaa0e92b929a10675b2851ac405ff8c06b5557adc0d",
    ((0, 2, 3), (0, 1, 2)): "3ea0c39daff2e9a3edfc5f80b71f367bf6f4c408b2c2dfd3cedd8b121e31a6e3",
    ((0, 2, 3), (0, 1, 3)): "13a0989cd8089c90b9759f58038dcf097f62ff578c32de09227c225735990f58",
    ((0, 2, 3), (0, 1, 4)): "4570e09673116114ffc20efdb2ed9668e7c7ff7abd0f55c5c873a5d5eb7231fc",
    ((0, 2, 4), (0, 1, 2)): "c1ea0889caa4f23cca8afd964a73d91f531e4ab331002eb318ce144264d72b3b",
    ((0, 2, 4), (0, 1, 3)): "b7304246fb380106729d8ace13e23d70f9e43ced08ec96711ed5ae6031d7e80d",
    ((0, 2, 4), (0, 1, 4)): "2ba948d9852e210b99441a170a5e474708dfdc0894f7ad0eb8c040a00d28f623",
    ((0, 2, 5), (0, 1, 2)): "da8bc50016f5b0d461edac34ca02112f5d977387d205cf7391e7fcd14c64e7fc",
    ((0, 2, 5), (0, 1, 3)): "dea2d1bba8245913026ee3308a0733ca37ef6289fe491a2740724630b216643b",
    ((0, 2, 5), (0, 1, 4)): "1d4e48918995efff55716699e273c4d86ced1e1a771596a713a774377193431d",
    ((0, 3, 4), (0, 1, 2)): "892f16fb369b78e08a3190b71516d491b4337c91b5ceb923541955d0b5dfa2b6",
    ((0, 3, 4), (0, 1, 3)): "968a9ce8ddb9a167cedd97c62958472b308d189be48bc7b4ee3f96abc3c1fb48",
    ((0, 3, 4), (0, 1, 4)): "13f6c6d9112b7896a8dd3714542cfaf52ee5d36842d05130e07deae10c69e590",
    ((0, 3, 5), (0, 1, 2)): "9eb1a3cd35d1c9ddff06253d63c1d7b4728242941b09f1bea4ab96f23b52c91f",
    ((0, 3, 5), (0, 1, 3)): "f59599d97f03a725580116b6ce68d48bff5c4675cf04a21c1c184df51b13417f",
    ((0, 3, 5), (0, 1, 4)): "081e99521b8015e0f9a286d02e147fddfda2005cf75e8d35c95f82073af8f98e",
    ((0, 4, 5), (0, 1, 2)): "81cd1f3e88fe86b48d5f8271bac020fa407689c9863b546fb0b015be26b515c3",
    ((0, 4, 5), (0, 1, 3)): "e02b7d8264f29ce2e9aefc4b00242083a720fc368953e6d1090390458fd6f2f3",
    ((0, 4, 5), (0, 1, 4)): "aa7c49445d22a9e3546ea39d08c6919298a62f6b5ce751d369515adc8f2683e8",
    ((1, 2, 3), (0, 1, 2)): "12c628fe3e014bf79f550d9efa9bdf5fb8d93ea2b7761bf13dfe5609e4903ae3",
    ((1, 2, 3), (0, 1, 3)): "f5b76ffefe8f009d46053a49eafbf583c8cfdfaef2061119ad3b574983f49742",
    ((1, 2, 3), (0, 1, 4)): "3241e92f784adf36bd04c0853701afff805793bcd3501c9734c938751425df01",
    ((1, 2, 4), (0, 1, 2)): "dc12aba6881492bd02c0aea80dd56df3f3e837977b801b44a891f0cd67698d72",
    ((1, 2, 4), (0, 1, 3)): "e6c15446a46bc2215b3a2c423ab6c9dd26e200b6308564a94d70da15c2c9467e",
    ((1, 2, 4), (0, 1, 4)): "b2b28404209dfc2f099beeb5d7228fdd09960866453434361671dff481508086",
    ((1, 2, 5), (0, 1, 2)): "e6502eea3fb4b21a170374eb1efd31a5404c6724ec7676e60352ca0eeacb855e",
    ((1, 2, 5), (0, 1, 3)): "d83bc1ddf52510f3c56db59c22f608d70896ba09f419f4b3a4cd350279926883",
    ((1, 2, 5), (0, 1, 4)): "f54d156b73a46d6d6e851f0fc260eb761a8432b09542202cdbaf8f59de33c174",
    ((1, 3, 4), (0, 1, 2)): "4c8fd05536dc8dddc756776d6f4903efceaf9c66a64b56fb7d1753986633b317",
    ((1, 3, 4), (0, 1, 3)): "0ddf6c6d9668cdb3c098d616165555159edf45e476088c1a57f7b7a468f4c6c6",
    ((1, 3, 4), (0, 1, 4)): "7dd03cb882ff25434f9c1dcc9c3203fbe0a4b9b2b641df6eafaea62c67c3c1e8",
    ((1, 3, 5), (0, 1, 2)): "63cce1798d133762dff946df90d7b9cc1f52f21cf1952f0c01705d815e753315",
    ((1, 3, 5), (0, 1, 3)): "8b44bd104010d30ab7dd63c7a067462a62b0ece483569eb67f64f9f4e5900765",
    ((1, 3, 5), (0, 1, 4)): "d16b3c7ce247d6a2360587bc85e8c5e047c9229b3cc9913ea82814c366afed28",
    ((1, 4, 5), (0, 1, 2)): "5daed7b1463e24aa605e7f122e11b6074c6f55ce7c3d09cade2dd926b441fa61",
    ((1, 4, 5), (0, 1, 3)): "b230e9f9031dcd578ac24643efc39305a0f468f63c0c915da840666f36bd82d3",
    ((1, 4, 5), (0, 1, 4)): "3b88c1056840267bfa950567a53430fa4135225fbd87f3ca29e1a6fdbe836148",
    ((2, 3, 4), (0, 1, 2)): "b9e5919820964eb00ad2ab834357128ede46d57e82005cf19f0fe16aa4ee123f",
    ((2, 3, 4), (0, 1, 3)): "e2ea6d1014621a37d782b85f61aa0d9a4ac01f6d2383eab981156b514e490f2f",
    ((2, 3, 4), (0, 1, 4)): "c434ccfed2c08f63177f35d52fc8a7f008068471ace7dfd1289abeefee1a2656",
    ((2, 3, 5), (0, 1, 2)): "67777c0ac76f08ae2f7dc552507e85fb6f73e0f66659e90256bdf9c250d3b026",
    ((2, 3, 5), (0, 1, 3)): "29ff04b6be13aa6f4db1f3d86916e859d5c0a16920cd2a3984d97272af9d4f78",
    ((2, 3, 5), (0, 1, 4)): "bf5ae4d00c221bfcf2e6f84706acb6955e471669736b71438e3d2de06c8d892b",
    ((2, 4, 5), (0, 1, 2)): "c9d8f1ac66d9fb1ebe5d64c7c530e4e86cd7a7dc72e8102bbbfc1208e69584cd",
    ((2, 4, 5), (0, 1, 3)): "434b93a419eb4757a1e2976c076753553cca6dfbce319f47b6572cc13ff8f4a6",
    ((2, 4, 5), (0, 1, 4)): "5b5cf031531535f86cf6e85090364d241516315c7a41248c23d06c2151a073f4",
    ((3, 4, 5), (0, 1, 2)): "47c42b6573713fc48130225866e6a19d1caceb13d4353ab7047fc4d520717ae0",
    ((3, 4, 5), (0, 1, 3)): "a637506ead9cc9d1218009e9139ccbfa37f3d55dd1e02cfeaea26d3ab01a8b2b",
    ((3, 4, 5), (0, 1, 4)): "a658cf001b386a431d7019a3df19a4c0ce7e9f735194c7d9feaaf5dc33c5d033",
}


# Pins for the two activation slabs on the exact routed SM86 shape.
DUAL_DIGESTS = {
    ((0, 1, 2), (0, 1, 2)): "d97fc51eb39990b7d06432f9b74baf0313aab5e040c887dc5a95f7677b4484e9",
    ((0, 1, 2), (0, 1, 3)): "b383c342fa13638273eed93b588f54c355a4181311aae397ba8d9d5f914bd1d1",
    ((0, 1, 2), (0, 1, 4)): "c8e3bb524b1a5e4c456e09df12e38258b7c685db79d6351ad0fb70236dfd565c",
    ((0, 1, 3), (0, 1, 2)): "bc2861416b2cec591efca45c49e078ea4876e9a0764c53d734f667d73eb203a5",
    ((0, 1, 3), (0, 1, 3)): "af0cb6f88f2bb9ec1ae03f06d7204b2a48e664268867784c3d86f7bf11989b37",
    ((0, 1, 3), (0, 1, 4)): "76ca0d1f47b5c714459a967c2946a4094a8f63ea83777554fc3d92c886d26319",
    ((0, 1, 4), (0, 1, 2)): "f27250348fffdcefa257a2ac20efd7414e4e9b8bd2779fd3c1b4ccc9fc7ffc92",
    ((0, 1, 4), (0, 1, 3)): "85fb7e3fc16ae395017b5a25f81e3bd506c13725fd5e043ce5c11169f2e36ec7",
    ((0, 1, 4), (0, 1, 4)): "421792ad005f77a74105b9663f622a8b1c0dedd88b07a534b9c36f71be212116",
    ((0, 1, 5), (0, 1, 2)): "4291d54320648ea01fa4b81491de1e937b013d7c315277347cf0f73a2cfca65c",
    ((0, 1, 5), (0, 1, 3)): "f54ac4d372ba8340792e3799f7a8fe4e0b974d179ff402983de5e602fa4ec6c5",
    ((0, 1, 5), (0, 1, 4)): "37ee7b07c78e3f241a6d7f36d03a3cb32f18cb0a82d1d7eb74e5108127184c13",
    ((0, 2, 3), (0, 1, 2)): "2bf1506325c6946f6d6b2cd77426cdfddec48c782b5ba2321d112248b02d97e9",
    ((0, 2, 3), (0, 1, 3)): "f2ffd8c8ee8db92d360c34d58caa0f3e23ebbf04beb0706e06bbb7609e591224",
    ((0, 2, 3), (0, 1, 4)): "536d30d4733699a65c3a447a3c6f8de32a61bb9b3397668895cc41168fe1f865",
    ((0, 2, 4), (0, 1, 2)): "474e0a43d16394bef9ff32aa5e0867e4a377efb9d09e123b6006503de3649587",
    ((0, 2, 4), (0, 1, 3)): "ee66d7717fc5aa0b6e2c88af40b60bbe149104d3c43355927940b199976e34cb",
    ((0, 2, 4), (0, 1, 4)): "51fa3322793c47a3014794d7a54382320beb1795cc28cabe50830b13b58759e9",
    ((0, 2, 5), (0, 1, 2)): "3d55665f19d4a00f55a89facc0abf40109f6ac35f5dba862ef8e547f8406316a",
    ((0, 2, 5), (0, 1, 3)): "d352cdd7c9b1516b4c231011b782393d2e65fbdb8732a98924c78ad0005c09f4",
    ((0, 2, 5), (0, 1, 4)): "a21bf0d376898a03a12c6d69f486a2fc5780e9ba259553e20e1278c5d4f19f06",
    ((0, 3, 4), (0, 1, 2)): "25745b3fa8d71e56557c6d218a444c4df4b26636df9f69871f69b4fb018e35bf",
    ((0, 3, 4), (0, 1, 3)): "ebee9cbb6413576b7d9c390c5f59ef6eb32bbcaddcb96904006e2e4f4b118889",
    ((0, 3, 4), (0, 1, 4)): "7f89c3900c80521705f3fd8da32d55b19f17877582987da087d752498ecb7119",
    ((0, 3, 5), (0, 1, 2)): "4091b003154558b3a797979c31e0bb762e701257c2f3608de884a9355e33d3a4",
    ((0, 3, 5), (0, 1, 3)): "b2566d5a84e41086f3f89a851c7e2f0ab6e5dc609059f63a8876b2a0bea9ea2a",
    ((0, 3, 5), (0, 1, 4)): "099f397f397688d82e1ce09e28368e9ba76eeabbede11ae4339ffc650b180688",
    ((0, 4, 5), (0, 1, 2)): "ab7c70af5acac320d5afad387488eddb5a02ad72ad1ff0d47711acf0b44ef0cd",
    ((0, 4, 5), (0, 1, 3)): "7baa577f968dda9dd6febe88a601412f74c4cc27efad9f7efc3247f75c0c4130",
    ((0, 4, 5), (0, 1, 4)): "1b92facf1c2d91cdc4bd3cf5d862e7753655e7aac1a18902fbc60e5874ef1394",
    ((1, 2, 3), (0, 1, 2)): "7182982a0bff6dabf5eb42f2f5ff4ae7d09dd9e859a69e9692dcc63b14bfba46",
    ((1, 2, 3), (0, 1, 3)): "2de097e736522d09ba0a30a5971a6b634ddf894b39912058e5168fc561115332",
    ((1, 2, 3), (0, 1, 4)): "2a8c12ccb561543b90b7ca03df24a1f495b3b1f787f13c47584a82ccd5d39aae",
    ((1, 2, 4), (0, 1, 2)): "ee2a81fc5e9654c898c52ecc8dbb7e49ef4dabf941ca9f99c1f25effca4786ad",
    ((1, 2, 4), (0, 1, 3)): "bc029e2d5fcdc1e12a2c87d7825aa0e1add03592bfd6d810756a138eb295c7f7",
    ((1, 2, 4), (0, 1, 4)): "256b7436b6a0a0096d8444df3be911e3d941d190fc9b40095e040642ed286d11",
    ((1, 2, 5), (0, 1, 2)): "0667aac296cc03ebbbc0f5d8e8b3a58aea44438276f03adebbf8243e3b814eb0",
    ((1, 2, 5), (0, 1, 3)): "6a5d910f4846bcbfa9ba9fecf886887549cec5093067f1f8eb41095192baeeff",
    ((1, 2, 5), (0, 1, 4)): "f5809ad1571f020d65eac36f60ea33dad94a992c2fe6ccf9a5553d85a474c570",
    ((1, 3, 4), (0, 1, 2)): "9cb1f9a31f10f3c7f0274a955717900c58c08aabf3f1f5ba98a8c8ee7174134f",
    ((1, 3, 4), (0, 1, 3)): "5a9ffdfc81fc5c8c7f222666aebe0c912703cff5794d401d55b2bb06d28106a6",
    ((1, 3, 4), (0, 1, 4)): "1ad1f06aad1a203db69601a8252e7a232ca52f9cb18add0c4cce32b1553cdd71",
    ((1, 3, 5), (0, 1, 2)): "a95cf1b8af4b0cf4a80eb4af132aa303fd59bd756d264fdb9c12abad29e685d4",
    ((1, 3, 5), (0, 1, 3)): "5f36a4d08d7cbdbfff85fcf9c9e592889021f225fa3ded493b945ff76c5d9aa9",
    ((1, 3, 5), (0, 1, 4)): "cd6f8af2492270ab81273254bec5a6ff919e11185b0df8f416d876dc7c3e0dd9",
    ((1, 4, 5), (0, 1, 2)): "523dde2ad5dd4427c026f78f8914b8bc2370ee3cd1a87820d99682ad1f701d2b",
    ((1, 4, 5), (0, 1, 3)): "457d50079bea646e6aed8cbd18efa5ef66cf326354eeb3fb4efffaf23009e413",
    ((1, 4, 5), (0, 1, 4)): "9f6eef2f33420cd529cebe6dcdf5bf5e7dcfe3520fe08220fe97da955a20879b",
    ((2, 3, 4), (0, 1, 2)): "f78f8007cd373db663a85f2b40d1f6bd35f922fff92799085f57e300f061e906",
    ((2, 3, 4), (0, 1, 3)): "e389f03e15ddcfa7106461cd8ef996ac97dc700c884c5456802e4eb53ddf7370",
    ((2, 3, 4), (0, 1, 4)): "80239dce0cfb73d28072bcd2d47decf01e1b9ea19638ff1f209a008ad8482ea3",
    ((2, 3, 5), (0, 1, 2)): "b95974a69211d04289ba1aa43eeb89bb9fff804a96e3379da0a2d4459699505d",
    ((2, 3, 5), (0, 1, 3)): "9303480d59bdb84e2a69f804273c820cf22f09495843523f5367c9ad8260feec",
    ((2, 3, 5), (0, 1, 4)): "057ce72a5f508f7866c9719e7f62e463bd5cee457640480d5c2b639b086cb2f9",
    ((2, 4, 5), (0, 1, 2)): "88b14534da2e83f71ae742d7760f59f1c8573795b2b60a3ff074d5a57f9bc33e",
    ((2, 4, 5), (0, 1, 3)): "b18290944837a10953d9a90aa7c3ab1cee2ba8903da8ed1f8fb363b33083fde0",
    ((2, 4, 5), (0, 1, 4)): "449aba3e678dceccaef7c2560c353b83fa359990beebf949bbb2dfb27f525319",
    ((3, 4, 5), (0, 1, 2)): "5149778e53d4d8ab5af550ce2cbc6bef2aaa1c45a9bdcdb0084e8f5bc0e0cdc7",
    ((3, 4, 5), (0, 1, 3)): "a5b0b803fa6e0a98fc4e0bbd31a47e68108c738afdbaf9a4cfbd7a9fe27748ea",
    ((3, 4, 5), (0, 1, 4)): "c04cb9f601f77d55065465381bd3dfadd6ce675aa11a90b47a5b2aa62aba48a4",
}


def digest(bits: tuple, *, short_bits=None, dual=False) -> str:
    """Return the pinned digest, excluding bool and float aliases of integer keys."""
    if type(bits) is not tuple or len(bits) != 3 or any(type(b) is not int for b in bits) or bits not in DIGESTS:
        raise ValueError("invalid layout bits")
    if type(dual) is not bool or (dual and short_bits is None):
        raise ValueError("dual activation slabs require both routed layouts")
    if short_bits is None:
        return DIGESTS[bits]
    if (type(short_bits) is not tuple or any(type(b) is not int for b in short_bits)
            or short_bits not in SHORT_GRAMMAR):
        raise ValueError("invalid short layout bits")
    return (DUAL_DIGESTS if dual else SHORT_DIGESTS)[bits, short_bits]


def _short_source(code, short_bits):
    """Emit the short fused SM86 case. Only the device grid identifies a remap."""
    strip = expert_layout._strip(short_bits)
    indices = expert_layout._indices(short_bits).rstrip().replace("\n", "\n    ")
    counter = _COUNTER.replace(b"im_layout_launches", b"im_short_mmq_launches").replace(
        b"ironmule_layout_calls", b"ironmule_short_mmq_calls")
    increment = _INCREMENT.replace(b"im_layout_launches", b"im_short_mmq_launches")
    device = b"""        if constexpr (has_fusion && type == GGML_TYPE_Q4_K && J == 8) {
            if (ids_dst && gridDim.x != ntj.z) {
""" + increment + b"    " + indices.encode() + b"""
            }
        }
"""
    host = f"""        if constexpr (has_fusion && type == GGML_TYPE_Q4_K && J == 8) {{
            if (cc == GGML_CUDA_CC_AMPERE_GA10X && args.ids_dst && nti == 8 &&
                    args.ntj > 0 && args.ntj <= 4096 && args.ncols_dst > 128 && args.ncols_dst <= 1024) {{
                im_grid = dim3(((args.ntj + {strip - 1}) / {strip}) * {8 * strip}, 1, ntzw);
            }}
        }}
""".encode()
    branch = b"        if constexpr (has_fusion && type == GGML_TYPE_Q4_K && J == 16) {"
    shared = b"    extern __shared__ int ids_dst_shared[]; // Stored at beginning of shared memory.\n"
    end = b"    // The fused kernel needs the whole K range"
    if (code.count(branch) != 2 or code.count(_COUNTER) != 1
            or code.count(shared) != 1 or code.count(end) != 1):
        raise ValueError("ambiguous short MMQ source anchors")
    before, middle, after = code.split(branch)
    code = before + device + branch + middle + host + branch + after
    # Block-uniform. Every live remapped tile writes MoE ids and synchronizes
    # before its first read. Empty and masked tiles return without a read.
    before, rest = code.split(shared)
    init, after = rest.split(end)
    guarded = b"""    if (!(has_fusion && type == GGML_TYPE_Q4_K && J == 8 && ids_dst && gridDim.x != ntj.z)) {
""" + b"".join(b"    " + line if line.strip() else line for line in init.rstrip().splitlines(True)) + b"""
    }

"""
    return (before + shared + guarded + end + after).replace(_COUNTER, _COUNTER + counter)


def _dual_source(code):
    """Stage both Q8 halves before computing the same two ordered dot products."""
    tile = (b"template <ggml_type type, int J, bool fallback, bool fixup, ggml_prec prec_src1, bool has_fusion>\n"
            b"static __device__ __forceinline__ void mul_mat_q_process_tile(")
    kernel = (b"template <ggml_type type, int J, bool fallback, ggml_prec prec_src1, bool has_fusion, "
              b"bool force_tiling = false>\n__launch_bounds__")
    address = b"    int * tile_x = tile_y + GGML_PAD(J*MMQ_TILE_Y_K, nwarps*warp_size);"
    loop = (b"    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {\n"
            b"        load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);")
    end = b"\n    if (fixup) {\n        write_back(sum, ids_dst, tmp_fixup"
    call = (b"        mul_mat_q_process_tile<type, J, fallback, fixup, prec_src1, has_fusion>\n"
            b"            (x, x_gate, offset_x, y + offset_y, ids_dst_shared, dst + offset_dst, tmp_fixup, y_scale_tile,")
    launch = b"        mul_mat_q<type, J, fallback, prec_src1, has_fusion><<<im_grid, block_dims, nbytes_shared, stream>>>\n"
    if any(code.count(anchor) != 1 for anchor in (tile, kernel, address, loop, end, call, launch)):
        raise ValueError("ambiguous dual activation slab source anchors")
    code = code.replace(tile, tile.replace(b"bool has_fusion>", b"bool has_fusion, bool dual_slab = false>"))
    code = code.replace(kernel, kernel.replace(b"bool force_tiling = false>",
                                                b"bool force_tiling = false, bool dual_slab = false>"))
    code = code.replace(address, b"""    constexpr int y_slab = GGML_PAD(J*MMQ_TILE_Y_K, nwarps*warp_size);
    int * tile_y_second = tile_y + y_slab;
    int * tile_x = tile_y + (dual_slab ? 2 : 1)*y_slab;""")
    code = code.replace(call, call.replace(b"prec_src1, has_fusion>", b"prec_src1, has_fusion, dual_slab>"))

    # Keep the fallback loop byte-identical apart from indentation. In the
    # specialized loop the original activation loads go to disjoint slabs.
    before, remainder = code.split(loop)
    original, after = remainder.split(end)
    fallback = b"\n".join(b"    " + line if line.strip() and not line.startswith(b"#") else line
                           for line in (loop + original.rstrip()).splitlines())
    tiled = b"""    if constexpr (dual_slab) {
        for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
            load_tiles(x, x_gate, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);
            const int * by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
            const int * by1 = by0 + ncols_y * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps*warp_size) {
                const int l = l0 + threadIdx.y*warp_size + threadIdx.x;
                tile_y[l] = by0[l];
                tile_y_second[l] = by1[l];
            }
            __syncthreads();
            vec_dot(tile_x, tile_y, sum, 0);
            vec_dot(tile_x, tile_y_second, sum, MMQ_TILE_NE_K);
            __syncthreads();
        }
    } else {
""" + fallback + b"\n    }\n"
    code = before + tiled + end + after

    before, remainder = code.split(launch)
    tail = b"             ntj_fd);\n"
    body, after = remainder.split(tail, 1)
    arguments = b"\n".join(b"        " + line for line in (body + tail).splitlines())
    dispatch = b"""        if constexpr (has_fusion && !fallback && type == GGML_TYPE_Q4_K &&
                      prec_src1 == GGML_PREC_Q8 && (J == 8 || J == 16)) {
            if (cc == GGML_CUDA_CC_AMPERE_GA10X && args.ids_dst && im_grid.x != args.ntj &&
                    args.nrows_x == 512 && args.ncols_x == 2048) {
                const int dual_shared = nbytes_shared + GGML_PAD(J*sizeof(block_q8_1_mmq), config.nthreads*sizeof(int));
                CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, J, fallback, prec_src1, has_fusion, false, true>), dual_shared);
                mul_mat_q<type, J, fallback, prec_src1, has_fusion, false, true><<<im_grid, block_dims, dual_shared, stream>>>
""" + arguments + b"""
                return;
            }
        }
"""
    return before + dispatch + launch + body + tail + after


def generate(stock: bytes, bits: tuple, *, short_bits=None, dual=False) -> bytes:
    """Count actual device executions, including graph replays, once per remapped grid."""
    binding = digest(bits, short_bits=short_bits, dual=dual)
    expected = digest(bits)
    code = expert_layout.generate(stock, bits)
    kernel = b"// The mul_mat_q kernel implements"
    remap = b"            if (ids_dst && gridDim.x != ntj.z) {\n"
    if code.count(kernel) != 1 or code.count(remap) != 1:
        raise ValueError("ambiguous layout instrumentation")
    code = code.replace(kernel, _COUNTER + kernel).replace(remap, remap + _INCREMENT)
    if sha(code) != expected:
        raise ValueError("layout generator differs from the pinned source")
    if short_bits is not None:
        expected = digest(bits, short_bits=short_bits)
        code = _short_source(code, short_bits)
        if sha(code) != expected:
            raise ValueError("short layout generator differs from the pinned source")
    if dual:
        code = _dual_source(code)
        if sha(code) != binding:
            raise ValueError("dual activation slab generator differs from the pinned source")
    return code


# Pins from llama-cpp-python 0.3.38. The nested helpers include "mmq.cuh"
# recursively, so the complete private CUDA include tree keeps its basenames.
HEADERS = "b35eb8803be3b1dd7d3c1871ed14d553e36e6f4ed9dd0a5e3b6a89414efd6bae"
PIN = "2ab47361d40a9ece25406c20693424a466c93bcb5cdb5c06cee8f9d03a806beb"
TARGET = Path("ggml/src/ggml-cuda/template-instances/mmq-instance-q4_k.cu")
_FOLDER = "ironmule-q4"
_MARKER = ".ironmule-q4.binding"
_PREFIX = "src/ggml-cuda/"
_STOCK = (b"// This file has been autogenerated by generate_cu_files.py, do not edit manually.\n\n"
          b'#include "../mmq.cuh"\n\nDECL_MMQ_CASE(GGML_TYPE_Q4_K);\n')


def _unit(bits, short_bits=None, dual=False):
    source = _STOCK.replace(b'"../mmq.cuh"', b'"ironmule-q4/mmq.cuh"')
    return source + b"""
extern "C" __attribute__((visibility("default"))) const char *ironmule_layout_sha256() {
    return "%s";
}
""" % digest(bits, short_bits=short_bits, dual=dual).encode()


def _check(path, *, directory=False):
    meta = path.lstat()
    if (meta.st_uid != os.getuid() or meta.st_mode & 0o022 or
            (not stat.S_ISDIR(meta.st_mode) if directory else
             not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1 or meta.st_size > 16*1024*1024)):
        raise ValueError(f"unsafe layout source: {path.name}")
    return stat.S_IMODE(meta.st_mode)


def _inventory(base):
    headers = {}
    size = 0
    for directory in ("include", "src", "src/ggml-cuda", "src/ggml-cuda/vendors"):
        folder = base / directory
        _check(folder, directory=True)
        for path in folder.iterdir():
            if path.suffix in (".cuh", ".h", ".hpp"):
                _check(path)
                size += path.stat().st_size
                if size > 16*1024*1024 or len(headers) >= 128:
                    raise ValueError("oversized layout header inventory")
                headers[str(path.relative_to(base))] = path.read_bytes()
    if sha(encode({k: sha(v) for k, v in headers.items()})) != HEADERS:
        raise ValueError("unexpected layout header inventory")
    return headers


@contextmanager
def _locked(tree):
    tree = Path(os.path.abspath(tree))
    if tree.resolve(strict=True) != tree:
        raise ValueError("symlink in private layout checkout")
    target = tree / TARGET
    for path in reversed(target.relative_to(tree).parents):
        _check(tree / path, directory=True)
    fd = os.open(target.parent, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mode = _check(target)
        if sha(_STOCK) != PIN:
            raise ValueError("invalid pinned Q4_K template")
        yield target, mode, _inventory(tree / "ggml")
    finally:
        os.close(fd)


def _copy(path, body, mode=0o600):
    with path.open("xb") as out:
        try:
            os.fchmod(out.fileno(), mode)
            out.write(body)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            path.unlink()
            raise


def _private_files(headers, bits, short_bits=None, dual=False):
    files = {name.removeprefix(_PREFIX): body for name, body in headers.items() if name.startswith(_PREFIX)}
    files["mmq.cuh"] = generate(files["mmq.cuh"], bits, short_bits=short_bits, dual=dual)
    return files


def _exists(path):
    return path.exists() or path.is_symlink()


def _rollback(target, backup):
    # Avoid allocating more disk space when a full build exhausts its quota.
    # Refresh mtime so Ninja cannot reuse the just-built specialized object.
    _check(backup.parent, directory=True)
    _check(backup)
    if backup.read_bytes() != _STOCK:
        raise ValueError("invalid Q4_K rollback copy")
    os.utime(backup)
    os.replace(backup, target)


def _restore(target, mode, headers):
    folder, marker = target.parent / _FOLDER, target.parent / _MARKER
    _check(target)
    current = target.read_bytes()
    if not _exists(marker):
        if current != _STOCK or _exists(folder):
            raise ValueError("unknown Q4_K template or unowned layout directory")
        return
    _check(marker)
    binding = marker.read_bytes()
    bits = next((key for key, value in DIGESTS.items() if value.encode() == binding), None)
    short_bits = None
    dual = False
    if bits is None:
        bits, short_bits = next((pair for pair, value in SHORT_DIGESTS.items()
                                 if value.encode() == binding), (None, None))
    if bits is None:
        bits, short_bits = next((pair for pair, value in DUAL_DIGESTS.items()
                                 if value.encode() == binding), (None, None))
        dual = True
    if bits is None:
        raise ValueError("unrecognized layout binding or template")
    unit = _unit(bits, short_bits, dual)
    if current not in (_STOCK, unit):
        raise ValueError("unrecognized layout binding or template")
    expected = _private_files(headers, bits, short_bits, dual)
    pending = folder / ".switch"
    backup = folder / ".rollback"
    if _exists(folder):
        _check(folder, directory=True)
        vendors = folder / "vendors"
        paths = list(folder.iterdir())
        if vendors in paths:
            _check(vendors, directory=True)
            paths.remove(vendors)
            paths.extend(vendors.iterdir())
        # A kill before the atomic switch, or during cleanup after restoring
        # stock, may leave a subset. Never remove unrelated or modified files.
        for file in paths:
            _check(file)
            body = file.read_bytes()
            if file == pending:
                if body != unit:
                    raise ValueError("unrecognized pending template")
            elif file == backup:
                if body != _STOCK:
                    raise ValueError("unrecognized rollback template")
            elif expected.pop(str(file.relative_to(folder)), None) != body:
                raise ValueError("unexpected private layout header")
        if current != _STOCK:
            if expected or backup not in paths or pending in paths or _check(backup) != mode:
                raise ValueError("incomplete active layout")
            _rollback(target, backup)
            paths.remove(backup)
        for path in paths:
            path.unlink()
        if vendors.exists():
            vendors.rmdir()
        folder.rmdir()
    elif current != _STOCK:
        raise ValueError("missing active layout")
    marker.unlink()


def recover(tree):
    """Remove recognized interrupted changes under the same exclusive build lock."""
    with _locked(tree) as args:
        _restore(*args)


@contextmanager
def specialize(tree, headers, bits, *, short_bits=None, dual=False):
    """Temporarily redirect only the pinned Q4_K instantiation, preserving its mode."""
    binding = digest(bits, short_bits=short_bits, dual=dual)
    with _locked(tree) as (target, mode, verified):
        if type(headers) is not dict or headers != verified:
            raise ValueError("unverified layout header inputs")
        _restore(target, mode, verified)
        folder = target.parent / _FOLDER
        files = _private_files(verified, bits, short_bits, dual)
        _copy(target.parent / _MARKER, binding.encode())
        try:
            folder.mkdir(mode=0o700)
            (folder / "vendors").mkdir(mode=0o700)
            for name, body in files.items():
                _copy(folder / name, body)
            pending = folder / ".switch"
            backup = folder / ".rollback"
            _copy(backup, _STOCK, mode)
            unit = _unit(bits, short_bits, dual)
            _copy(pending, unit, mode)
            os.replace(pending, target)
            try:
                yield binding
            finally:
                # Revert a known switch even when an unrelated newly appeared
                # file subsequently prevents cleanup of the private directory.
                _check(target)
                if target.read_bytes() != unit:
                    raise ValueError("Q4_K template changed during build")
                _rollback(target, backup)
        finally:
            _restore(target, mode, verified)
