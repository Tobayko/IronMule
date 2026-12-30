"""Connect the sealed CPU profile to its arithmetic veto and readable history."""

import sys

from ironmule._experience_store import encode, sha

from . import dream_census337_archive as audit
from . import dream_census338 as profile
from . import dream_group_record as paired
from . import dream_offline_record as journal
from . import dream_serving335_memory as prior
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "fa05bd762e63b0395ccca73654b52e43fbccb6d639284af074d12c68c58e6f49"
NAME = "census339"
FROM = "serving335"
PREDECESSOR = "lesson335.json"
PRIOR_TRIAL = "attest334.json"
TRIAL = "attest338.json"
MODULES = (
    "census339_memory",
    "census336",
    "census336_worker",
    "census337",
    "census337_check",
    "census337_archive",
    "census338",
    "recall",
    "group_record",
)
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in (*prior.INPUTS, PRIOR_TRIAL, "account335.json")
}
PINS = {
    "attest338.json": "1db20b750e51cc7f60aaabf099789b912e6a8aabe3cb37d89d08471b42a4ace0",
    "build336-checked.json": "ed2964fd185b21ae8b474ad14087ed6f4accbce6084a728d64136858a288ce71",
    "build336-checked.monitor": "a24d8fee35c47bc39e4b81903e39f8feed7601f7b15b8bba99d190af83a4c6a2",
    "build336-release.json": "79ca04f3478040e127550aae3e68876c0a98f5acec5634c98276ec0b4b18ca77",
    "build336-release.monitor": "ab62af5fca5675c36a12003017f0a1e9744109819e0dfa2d4b157425217f5edd",
    "build336.py": "043404c0a989d24d2afeab1c0a13cb7ef9f4c3532ba6b9b4587313d03b6d4377",
    "fault336.json": "493ca09a0e90504cc9ac07591606bbcfc09ea7071357504bb141dde897df491f",
    "gate337.py": "538f5121f8b421e1db7c1d93c5a113481adb4195e4b32e5a11d6f6133faac039",
    "launch336.py": "cfbe373a7f4242e71ebcade2fd4f7771ae76cc1d45186734b5ace5a5ce9d2f4a",
    "lesson335.json": "bf9a434de8051b8410e8e90b57673d546df29c7a80f2ddeb0d576431da6827ea",
    "monitor337.z": "1d27c18e259cc5940800ea03ba19a405d44c6c96dbfe229e72a6c6d117eac591",
    "mutate338.json": "da0d3d182b003fe66fa366e0ae0fd6ec182a8a90fa941ea598c6eb91511ce541",
    "mutate338.py": "4a0c74362a5eab7abc7694269f57c0ec64cef6749a8adc90f53c4328dbd8677d",
    "plan336.json": "af81c933dd65fe2f478ef88d8c9d29c022a7ebd9679e7dae9b90a1a2e7768510",
    "plan336.py": "bcef0dec74c36bf350e93ad129d8226d60efc265d5457f131d33b14655ea11da",
    "prepare336.py": "9abf409582eee2e10455f405ca51acf304f284cbb82a4906df68b50d202a3aaa",
    "qualified336.json": "9c6bfe0b4cefd2634320176c43e2c66abdc6be5877e53a703dfb4fcf98109555",
    "receipts337.json": "8904d8fa07752cbfa15c5960d72fcbed39b56a03701bd1c5eaa6ffdf7976e4c5",
    "record336.py": "3e484ec17eed0e7539aeb6650043283cf6cb47c66fb90ead084778dbd1f0ae62",
    "restored336.json": "8d07655b425b4ab4b360279d90951babdb2b488d612a3c2d2ce5053394b6cbc3",
    "score338.py": "60b0b8a4ada5a53cf41f9c5df87c3976430c31fe0efc3da83d331266bfa195ba",
    "source336.json": "461fe0a49c632c63ef650f5b0224307ef53d94c511b7a07b22c7053b51d321f3",
    "staged336.json": "52976b0d98f420a132ce5cf2d7a7db6011514568e7529acde1ca2fb78695ac48",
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
    "wave336-timed-0.z": "0ab656b63262a31c77ee40efd0c1d32f8ddc076d22a397dea13d65a70922e699",
    "wave336-timed-1.z": "4fdbf51657c6094ebca56a441e13e546c1982f2be06ccc6ee9aabe838d4d0270",
    "wave336-timed-2.z": "6a08c895718a2796bbba3605d08795cf930cbbc5952ff426fedbd28ea7971561",
    "wave336-timed-3.z": "8fe99268dad0bbeefadffbd19cb02b7135f9205326e78e34b4494400c49f94eb",
    "wave336-timed-4.z": "132b54a9e3b8e778e1dc7d3ea7c8205619a583453a18d71ea509d59eeea23f43",
}
OTHER = {
    "ironmule/_experience_store.py": "8726972ebda89b1a6d123f628379747a800bd7d51431e6c1ac6bf64039dc0cdc",
    "ironmule/experience.py": "7dee47d8d02aec724f3071db056daa8609da6a84f495bb727286ce0be5104085",
    "ironmule/experience_recovery.py": "731842bf8c57ab9e4a998c25b7d08c73c95a4e57b3cba96410aefee03206a359",
    "ironmule/ggml_engine.py": "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
    "lab/portable_gpu/dream_address329_memory.py": "b1fe11b01f2a254bb1776e4520eb38a27931adae47af3b294af848c1c4617c5d",
    "lab/portable_gpu/dream_ancestors333.py": "5d7393b17a0b9aade5bc27fe133b17deb7a98fa356df68a32512a9b75d54407f",
    "lab/portable_gpu/dream_census336.py": "1d665967cfc755442a4591ae15325b83795710f2d2535540c52f247008c43d43",
    "lab/portable_gpu/dream_census336_worker.py": "c8745c4006b1b4189f48108ee991c95dd9e75d93eff6011186e46d7e4e0613da",
    "lab/portable_gpu/dream_census337.py": "ca09e101fae3270aee6b42a0d31a0777243fe95ca54d73d3da40ab3d1b6d10bf",
    "lab/portable_gpu/dream_census337_archive.py": "06993b040cec5f92da4daa3d5c84581da66abcc8f742b54ed0132d73a92413ff",
    "lab/portable_gpu/dream_census337_check.py": "03401b5e99a4028415b58c6cc8d6d94bc13d547250d0d68b7ef7ecf048816047",
    "lab/portable_gpu/dream_census338.py": "a78cc5a28b389e24fa3809d9bf649e791f08bb527c1515bb2b89233a55f9a980",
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
    "lab/portable_gpu/dream_spans315.py": "5df022401023150f31e51c119a1e929bba37eedf847207cb3e11ff3b1289be38",
    "tests/engine/test_dream_ancestors333.py": "c826cdd4d924a5ac4fe777fe93adafe62bfbcbc78ff2ea6cc9199752fa2e55a0",
    "tests/engine/test_dream_census337.py": "950e42a1da869617652ae0e3c7005237ea3c70563811ff13e5488f416d7e4cfe",
    "tests/engine/test_dream_serving331.py": "9234d91053dc13a456dd8903ef201f4f21d03829f90534bdee4425155f469555",
}


def read(folder):
    return journal.pinned(sys.modules[__name__], folder)


def reconcile(raw):
    parent = journal.origin(sys.modules[__name__], raw)
    report = profile.diagnose(raw)
    receipts = audit.load(raw, "receipts337")
    receipt_fields = ("workers", "peak_rss_kib", "build_ns", "process_wall_ns")
    audit.same(
        receipts["resources"],
        {key: report["resource"][key] for key in receipt_fields},
    )
    audit.same(
        audit.load(raw, "qualified336"),
        {**receipts["criteria"], "stamp": audit.load(raw, "qualified336")["stamp"]},
    )
    audit.same(receipts["criteria"]["checked"], report["qualification"])
    need(
        encode(report) + b"\n" == raw[TRIAL]
        and report["qualification"]["requests"] == 50
        and report["resource"]["workers"] == 20
        and report["resource"]["prefill_nodes"] == 14074
        and report["resource"]["decode_nodes"] == 6356
        and report["confirmed_on_other_workloads"]
        and report["next"] == report["prediction"] == "dense_2048_8192"
        and not any(
            report[k]
            for k in ("adopt", "cause_confirmed", "hardware_limit", "g2", "usd")
        ),
        "unverified diagnostic",
    )
    restored = audit.load(raw, "restored336")
    reject = audit.load(raw, "mutate338")
    need(
        restored["identity"]
        and restored["lesson"] == PARENT
        and not restored["launch"]
        and restored["entries"] == 353
        and restored["count"] == 77
        and reject["observed"] == sum(reject["rejected"].values()) == 151
        and parent["forecast_rejected"]
        and parent["report"]["timed"] == 720,
        "changed parent or failed controls",
    )
    return parent, report, reject


def diagnose(results):
    parent, report, reject = results
    target = report["prediction"]
    groups = report["groups"]
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS[TRIAL],
        "level": "real_cpu_four_blocks_cold_greedy_observation",
        "episodes": [
            {
                "design": audit.PLAN,
                "intervention": "instrument_both_workers_without_changing_arithmetic",
                "ablation": "observer_off_and_identical_grouped_parent",
                "hypothesis": "largest_prefill_shape_still_leads_on_other_workloads",
                "observed": "same_rank_on_pooled_holdout",
                "counterexample": "gate_up_leads_on_149_pairs",
                "evidence": PINS[TRIAL],
                "treatment": "diagnostic_only",
                "unknown": "speed_of_a_replacement_and_device_transfer",
            }
        ],
        "report": {
            "target": target,
            "binaries": audit.panel.BINARY,
            "identity": audit.panel.check.identity("stock"),
            "orders": 2,
            "controls": 2,
            "timed": 84,
            "traced": 28,
            "resource": report["resource"],
            "checked": report["qualification"],
            "mutations": reject["observed"],
            "views": {
                k: {
                    "largest": v["rank"][0],
                    "share": v["scenario"][target]["max_wall_fraction"],
                    "if_twice": v["scenario"][target]["if_twice_wall"],
                    "small_down": v["scenario"]["small"]["max_wall_fraction"],
                    "observer": v["clock_cost_against_faster_control"],
                    "spread": v["control_spread"],
                }
                for k, v in groups.items()
            },
        },
        "skip": [
            *parent["skip"],
            "rank_cpu_interventions_from_expert_histograms_alone",
        ],
        "unresolved": [
            *parent["unresolved"],
            "dense_time_reduction_requires_new_intervention_and_fresh_inputs",
        ],
        "forecast_rejected": False,
        "training_labels": 0,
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
        "required": "controlled_dense_cpu_intervention_with_both_local_controls",
        **p.plan.DENY,
    }


def remember(store, folder, *, checkpoint, lesson):
    return paired.remember(
        sys.modules[__name__], store, folder, checkpoint=checkpoint, lesson=lesson
    )
