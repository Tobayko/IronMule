"""Record the CPU transfer, forecasts, errors and vetoes with the prior intact."""

import sys

from ironmule._experience_store import encode, sha

from . import dream_address329_memory as prior
from . import dream_envelope334 as sense
from . import dream_group_record as paired
from . import dream_offline_record as journal
from . import dream_serving332 as review
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "ed8b62abefcecb9e5788e4605b6f74b5e3010b7ab3e8dbb0f88aab56f60aa64b"
NAME = "serving335"
FROM = "address329"
PREDECESSOR = "lesson329.json"
PRIOR_TRIAL = "attest328.json"
TRIAL = "attest334.json"
MODULES = (
    "serving335_memory",
    "serving330",
    "serving330_worker",
    "serving331_check",
    "serving331",
    "serving332",
    "envelope334",
    "ancestors333",
    "recall",
    "group_record",
)
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in (*prior.INPUTS, PRIOR_TRIAL, "assessment.json", "packet.json")
}
PINS = {
    "account335.json": "2b25497013b6ba50fa0da61859590e92fdaa89c9562b95e2d67d1cc6cea40274",
    "attest334.json": "9c87b1e231c1a263654285c33a148b3cecd2c3ad919c5f5c5f071dd374108f61",
    "build330-checked.json": "d60b65dd401bf11de38fbc69ded785827f1f72188d5d51dda9de943ec9d41c4d",
    "build330-checked.monitor": "3abd7be795aec765c9369602ad547ac6f4ac8f811271f6060ec8012bc04d87b2",
    "build330-release.json": "07b5e54d1af11fe9fc1b6b779ebb763a1e20a35c5dda28bb6c313c015f6819c7",
    "build330-release.monitor": "86667867bb82d95921828cebe1d5e35931ce74f57b23612166a1c698523e5315",
    "build330.py": "7b97891e196b8fdf703b372e9efeefd547fe8eccc57a77c50ef53e66716ca9dc",
    "comparison111.json": "861ff070ecbae404b58cee6e2c5f80163a3de6fa6d01d7e17ccb01aaecde0b28",
    "continuation332.json": "dc49ba380ed5e25641368644677fd220c3b051147114a2eb708d8dea3dfa7f56",
    "continue332.py": "64c111669de60a9106ffe1a64329b03fe71d5a2a726a80176fdf456dddf58eb2",
    "deep333.json": "529ec8691c710039d8c0054401810b72429d5f04d902a6c0b6db483483b82280",
    "details334.z": "7767d1af809fa9389d657080d2165c1a85c881d94786a17f7d072558ae994b36",
    "faults332.json": "875661f29246043ec9b5cacc44d54564a138f58651c8b798e5d96fc0ff154d0a",
    "launch330.py": "3647adc2f372069a90f6bfe4f0a6117f12adb46aee08e853239124f9a0ad03cd",
    "lesson329.json": "77c83f70aea30cdb28342418dd5b4bc97a383d948437861d427bf461139b64d4",
    "mutate332.json": "50c6ad33dfeaff199c0efa76bfde153bd00ee1bd12d265bdacdda3290cde2f85",
    "pre331.md": "0aa260692c9ab7e52e88797673ebf04f25503e547e538e0dc70734d7513b7a6c",
    "pre334.md": "bead2f1b28c3f53b1266f5bc1a9a6b002736ba05c96ffce767b7923f6ec90b9c",
    "preregister331.json": "558178204902d014f5e7634c5b723df9dc2b3401e039affde1761876c94a1779",
    "qualified330.json": "e576c0da17e4f25a2372ccd54f3cc9978e1a66c9a209b7a4c7758645059fe4cb",
    "qualify330.py": "42f84e25e0b6454f43b7a0a32115763359d239ca51c6842320118ce5daad8e68",
    "record330.py": "dcea790562857a7aaf323d8b5563524c1217a194a821f0d14f9a60005c06b577",
    "restored330.json": "7e93bf83cb43404c2b613ca4cdfb02385eb9cd0aaafe6a86ff497eccc35d4ce6",
    "result331.json": "28064f0b8d5bfa3ff13056fe1c5a337e59d7137864b0dd183dc48d744232d8cc",
    "source330.json": "47f2a81bbd6073a53b2a2ea6d45f38d001d3072cb718262f90916dfd8e0fec8d",
    "staged330.json": "c5424b5199b6b92634394a0cb2fcb339be34969d87136a92e6295eee3f40d0b1",
    "timing331.py": "03472cbcc8a2c7eef32380339f3c4bca9ef6b3ef3a98bc7cb8f3559e08405063",
    "wave330-checked-0.z": "24ee8192e60b84d361013e2ba8535a80d04e4b6b797b7df3c5b607c61c36185c",
    "wave330-checked-1.z": "3c6a8f8813ec5764a260d95bd2dcdb20ad4d210a97b90ec9b464a128b736339b",
    "wave330-checked-2.z": "f1533990671996505cc8d871c3d611c846e9553cb252b6d7b97ad13da4322372",
    "wave330-checked-3.z": "51a50c1f5bae7a9eabda8888d92d2862c4336a923c4b08cf0e3df0bee452aff3",
    "wave330-exact-0.z": "061a9800e2f4ea6d38942255af5a8a96de35a6a4b5e2d9c96d42a5c158a1f012",
    "wave330-exact-1.z": "f4be3117b29ee8403b94cc932941137c2bb2e16d90ac0bb348f743fce7f83f7f",
    "wave330-exact-2.z": "8f9c4915c5ee49da794cdfd8e21ec061c993fd10357bb7ce61a52fff66c99453",
    "wave330-exact-3.z": "679428746107678119c798378b025b6f907633ab4c8964e7804e8ceb3d013e65",
    "wave330-stock-0.z": "a636ece5c2fb8c7f22336a25eb40875f5ba7b32565edc647250bb41730977b92",
    "wave330-stock-1.z": "a5248eef4ee63d7db3aca19d9463e40a250fada4892044418f5dcdc503ad848e",
    "wave330-stock-2.z": "61af5d3e1ea2ea3e1cf836392772353535c832b62c78bb1e5970ce9f8367e180",
    "wave330-stock-3.z": "9101ff24f259a7b4ed92fd32cec7272134bb71bfecc8df1736da2b9f1fa27da5",
    "wave330-timed-0.z": "2f1f9b2a3d71bb3d81aae3b7df717555e02e6ff64f858a0d252dad39aa04caf8",
    "wave330-timed-1.z": "5586d211ce36bb72ca3aef6b6c515b2fbb39519a51a10afadc41a0d0974aad10",
    "wave330-timed-10.z": "9a4112fae4a2f463e3cb8789ef0f8ff5c751b1f4bbc573ea4ab5c5c9d8393035",
    "wave330-timed-11.z": "506b6b964353b3644f6fc941414c941be9bd1739bc7da1e73a02452f584e1cd9",
    "wave330-timed-2.z": "7381b9f1a39f14462ebe87863d0ce5ce8c709adacb1214892d0374017edc7866",
    "wave330-timed-3.z": "eee4438c18f53b97705566ab38b38c86f11c9a0999c212450784d0b8d92b84e6",
    "wave330-timed-4.z": "b8ecbd7608cde6e9e84d05b6f508174f767a1600f8488018e312aa615eed2eec",
    "wave330-timed-5.z": "359665369722b8b8d4ac2d4275f9621defd3a63baf29b7245d95cf97635a347e",
    "wave330-timed-6.z": "5dfec71beac9fc26c811c54bfb72e3f9178235b9551192d28b647eefbb7b285d",
    "wave330-timed-7.z": "ccc762128b7957b13c973f151591863307d1a67982ee7cd453b31d8033fd98b1",
    "wave330-timed-8.z": "af04a72906fffd2fd3de816f348e639c6acadfbd90eb94eeb8ce5cbfbcf088c6",
    "wave330-timed-9.z": "43b827e8b4632a12fd11f7b5777bf16ca2de2101d76723ac90a842e1e17014a7",
}
OTHER = {
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "lab/portable_gpu/dream_address329_memory.py": "b1fe11b01f2a254bb1776e4520eb38a27931adae47af3b294af848c1c4617c5d",
    "lab/portable_gpu/dream_ancestors333.py": "5d7393b17a0b9aade5bc27fe133b17deb7a98fa356df68a32512a9b75d54407f",
    "lab/portable_gpu/dream_envelope334.py": "9a0b12935ef0fcb1de0e7bd9e29510682e91d9f9aa520385d92fb6b9c65b6262",
    "lab/portable_gpu/dream_expert110_profile.py": "4830bad0292b8e0abfdd3cec161aea7dcb51a3e7d480a3facc3c7ac8c45d365d",
    "lab/portable_gpu/dream_expert110_split.py": "099e0b53807e0788e08f89476498dd0ee92d084b5cfe699d8de82e950eba726c",
    "lab/portable_gpu/dream_expert110_worker.py": "cc44d4c55f9dbf8fcbc3d44c66f234368020e4f070dc16565a40f32b9944982a",
    "lab/portable_gpu/dream_expert111_build.py": "a42a739a56fc6b9bba071651526680e2ea5747ce2e9d5503b53b8b6908f0d6c1",
    "lab/portable_gpu/dream_expert111_codegen.py": "23886a935671faa56eb77e402288c6b85e1292e7ad1fffbc8319c8b1b9e78fdc",
    "lab/portable_gpu/dream_group_record.py": "5ca1daf51ffb55d09fb085908cb8a662b6f5d5ed678f06135daab43d984c8451",
    "lab/portable_gpu/dream_inner105_profile.py": "d3c1d02eaecef13ee6348093406212e1dcc2c7107dd6b8d00d9ec5c45feeedc4",
    "lab/portable_gpu/dream_inner105_trial.py": "6a7ab91ad98921067c5c61e0e687ba771ddf33b26af7211b613debfc0a0a4f00",
    "lab/portable_gpu/dream_native_cpu.py": "009ef0e9e48626208aafc93d53ca5a24cf526268f8f9898301a2c1915e75a3de",
    "lab/portable_gpu/dream_packed308.py": "123c3778a165a44dec7b757ebce8f6ed97b63eae06c88d66719e37ed30859198",
    "lab/portable_gpu/dream_recall.py": "875f9975bc5f9ec08bc7b5c58beb8353dc7ee385fa96cf7c86d5317e08685a62",
    "lab/portable_gpu/dream_serving330.py": "44fb9b71615c1851a500fb79cfb43a71921551553b3af4de0c09410644f1255e",
    "lab/portable_gpu/dream_serving330_worker.py": "6292a95d21ab32cd8440c63b45e16e09ac9827864d61c1d0d10e26ca94c0711d",
    "lab/portable_gpu/dream_serving331.py": "cbce5fa7b705851861a1fce7ce98219bb0fe81cbb49531c453ef3e08933fef9b",
    "lab/portable_gpu/dream_serving331_check.py": "3f259d2c9017c90a483b1a9143c38f0b1d168d459828d280801499b852abc3c8",
    "lab/portable_gpu/dream_serving332.py": "30adf59d8faaea66219fac8113f79fd5287d5184a5da382093db459a4a003a4a",
    "lab/portable_gpu/dream_spans315.py": "5df022401023150f31e51c119a1e929bba37eedf847207cb3e11ff3b1289be38",
    "tests/engine/test_dream_ancestors333.py": "c826cdd4d924a5ac4fe777fe93adafe62bfbcbc78ff2ea6cc9199752fa2e55a0",
    "tests/engine/test_dream_serving331.py": "9234d91053dc13a456dd8903ef201f4f21d03829f90534bdee4425155f469555",
}


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    report, details = sense.diagnose(raw)
    need(
        encode(report) + b"\n" == raw[TRIAL]
        and review.unpack(raw["details334.z"]) == details
        and len(set(review.load(raw, "mutate332")))
        == len(review.load(raw, "mutate332"))
        == 117,
        "different retrospective",
    )
    scores = review.load(raw, "result331")
    restore = review.load(raw, "deep333")
    origin = review.load(raw, "restored330")
    need(
        restore["identical"] is True
        and restore["prefix"] == 347
        and restore["result"]["hops"] == 2
        and restore["result"]["adopt"] is False
        and restore["source"] == OTHER["lab/portable_gpu/dream_ancestors333.py"]
        and origin["entries"] == restore["from_count"] == 351
        and origin["identity"] is True
        and origin["lesson"] == PARENT
        and origin["launch"] is False,
        "unexpected replay",
    )
    return parent, report, scores, restore


def diagnose(results):
    parent, report, scores, restore = results
    all_groups = {arm: scores["summary"][arm]["all"] for arm in ("GGML", "M")}
    need(
        scores["runs"] == 720
        and scores["check"]["prompts"] == 62
        and scores["all_positive"] is False
        and all(
            item["strict"] < item["directions"] == 120 for item in all_groups.values()
        )
        and report["resource"]["workers"] == 24
        and not report["eligible"]
        and report["fixed_residual_assumption"] is True,
        "unexpected trial decision",
    )
    core = {}
    for arm in ("GGML", "M"):
        measured = scores["summary"][arm]
        core[arm] = {
            key: {
                "strict": metric["strict"],
                "directions": metric["directions"],
                "strict_pairs": metric["strict_pairs"],
                "median_gain": {
                    name: metric["metrics"][name]["median"]
                    for name in ("prefill", "matrix", "cpu", "first", "finish", "wall")
                },
                "misses": metric["misses"],
                "mae_55": metric["mae_55"],
                "remaining_if_free": report["grouped"][arm][key]["still_blocked"][
                    "all_free"
                ],
            }
            for key, metric in measured.items()
        }
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS[TRIAL],
        "level": "real_cpu_four_blocks_cold_greedy_observation",
        "episodes": [
            {
                "design": PINS["preregister331.json"],
                "intervention": review.UNIT,
                "ablation": "upstream_grouped_and_packed_two_workers",
                "hypothesis": "isolated_packed_gain_transfers_to_every_cold_wave",
                "outcome": "strict_transfer_veto",
                "evidence": PINS["result331.json"],
                "unresolved": "dense_down_decode_and_service_components",
                "clocks": PINS["details334.z"],
            },
            {
                "design": PINS["pre334.md"],
                "intervention": "time_interval_removal_assumption",
                "ablation": "full_or_half_credit_for_all_or_only_55_pairs",
                "hypothesis": "eligible_windows_can_cover_all_misses",
                "outcome": "sensitivity_only",
                "evidence": PINS[TRIAL],
                "unresolved": "coupling_outside_the_measured_intervals",
            },
            {
                "design": "historical_replay",
                "intervention": restore["source"],
                "ablation": "verify_two_link_rollback",
                "hypothesis": "older_prefix_readable",
                "outcome": "recovered_into_private_copy",
                "evidence": PINS["deep333.json"],
                "unresolved": "newer_heads_still_require_their_own_frames",
            },
        ],
        "report": {
            "summary": core,
            "checked": scores["check"],
            "controls": 2,
            "orders": 2,
            "timed": scores["runs"],
            "mutations": 117,
            "technical_failures": PINS["faults332.json"],
            "resource": {
                **report["resource"],
                "peak_rss_kib": scores["max_rss_kib"],
                "wall_ns": scores["wall_ns"],
                "process_ns": scores["process_ns"],
            },
            "cpu": review.check.CPU,
            "model": review.check.MODEL,
            "binary": review.check.RELEASE,
            "blocks": 4,
            "labels": "numerical_diagnostics_only",
        },
        "forecast_rejected": True,
        "skip": [*parent["skip"], "repeat_unchanged_packed_arm_to_seek_better_timing"],
        "unresolved": [
            *parent["unresolved"],
            "unattributed_cpu_prefill_residual_and_gpu_transfer",
        ],
        "model_answers": None,
        "device_pairs": None,
        "isolated_only": True,
        "metric_deltas": PINS["result331.json"],
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "different_intervention_on_measured_residual_with_local_controls",
        **p.plan.DENY,
    }


def remember(store, folder, *, checkpoint, lesson):
    return paired.remember(
        sys.modules[__name__], store, folder, checkpoint=checkpoint, lesson=lesson
    )
