"""
Jackal offline training configuration.

This module only configures the vendored DreamerV3 implementation in
``algorithms/dreamerv3``. Project-specific algorithm variants are intentionally
not part of the open-source layout.
"""


JACKAL_CONFIGS = {
    "jackal": {
        "batch_size": 16,
        "batch_length": 64,
        "report_length": 64,
        "replay_context": 0,
        "consec_train": 1,
        "consec_report": 1,
        "replay": {
            "size": int(1e6),
            "online": False,
            "chunksize": 1024,
        },
        "run": {
            "steps": int(1e5),
            "log_every": 5,
            "report_every": 30,
            "save_every": 300,
            "report_batches": 1,
        },
        "logger": {
            "outputs": ["jsonl", "tensorboard", "scope"],
        },
        "jax": {
            "platform": "cuda",
            "prealloc": True,
            "compute_dtype": "float32",
        },
    },
    "jackal_multigpu": {
        "batch_size": 32,
        "batch_length": 64,
        "report_length": 64,
        "replay_context": 0,
        "consec_train": 1,
        "consec_report": 1,
        "replay": {
            "size": int(2e6),
            "online": False,
            "chunksize": 1024,
        },
        "run": {
            "steps": int(2e5),
            "log_every": 5,
            "report_every": 30,
            "save_every": 300,
            "report_batches": 1,
        },
        "logger": {
            "outputs": ["jsonl", "tensorboard", "scope"],
        },
        "jax": {
            "platform": "cuda",
            "prealloc": True,
            "policy_devices": [0],
            "train_devices": [0, 1, 2, 3, 4, 5, 6, 7],
        },
    },
    "jackal_smalldata": {
        "batch_size": 32,
        "batch_length": 64,
        "report_length": 64,
        "replay_context": 0,
        "consec_train": 1,
        "consec_report": 1,
        "replay": {
            "size": int(2e6),
            "online": False,
            "chunksize": 1024,
        },
        "run": {
            "steps": int(5e6),
            "log_every": 5,
            "report_every": 30,
            "save_every": 300,
            "report_batches": 1,
        },
        "logger": {
            "outputs": ["jsonl", "tensorboard", "scope"],
        },
        "jax": {
            "platform": "cuda",
            "prealloc": True,
            "compute_dtype": "float32",
            "policy_devices": [0],
            "train_devices": [0, 1, 2, 3, 4, 5, 6, 7],
        },
        "agent": {
            "loss_scales": {
                "rec": 1.0,
                "rew": 1.0,
                "con": 1.0,
                "dyn": 1.0,
                "rep": 0.1,
                "policy": 0.1,
                "value": 0.1,
                "repval": 0.1,
            },
            "imag_loss": {
                "actent": 3e-3,
            },
        },
    },
    "jackal_debug": {
        "batch_size": 4,
        "batch_length": 16,
        "report_length": 8,
        "replay_context": 0,
        "consec_train": 1,
        "consec_report": 1,
        "replay": {
            "size": int(1e4),
            "online": False,
            "chunksize": 256,
        },
        "run": {
            "steps": 1000,
            "log_every": 10,
            "report_every": 50,
            "save_every": 100,
            "report_batches": 1,
        },
        "jax": {
            "platform": "cuda",
            "prealloc": False,
        },
    },
}


MODEL_SIZE_CONFIGS = {
    "12m": {
        "agent": {
            ".*\\.rssm": {"deter\\b": 2048, "hidden": 256, "classes": 16},
            ".*\\.depth": 16,
            ".*\\.units": 256,
        }
    },
    "25m": {
        "agent": {
            ".*\\.rssm": {"deter\\b": 3072, "hidden": 384, "classes": 24},
            ".*\\.depth": 24,
            ".*\\.units": 384,
        }
    },
    "50m": {
        "agent": {
            ".*\\.rssm": {"deter\\b": 4096, "hidden": 512, "classes": 32},
            ".*\\.depth": 32,
            ".*\\.units": 512,
        }
    },
    "100m": {
        "agent": {
            ".*\\.rssm": {"deter\\b": 6144, "hidden": 768, "classes": 48},
            ".*\\.depth": 48,
            ".*\\.units": 768,
        }
    },
    "200m": {
        "agent": {
            ".*\\.rssm": {"deter\\b": 8192, "hidden": 1024, "classes": 64},
            ".*\\.depth": 64,
            ".*\\.units": 1024,
        }
    },
}


def get_config(config_name="jackal", model_size="50m"):
    """Return a Jackal config merged with a DreamerV3 model-size override."""
    if config_name not in JACKAL_CONFIGS:
        raise ValueError(f"Unknown config: {config_name}")
    if model_size not in MODEL_SIZE_CONFIGS:
        raise ValueError(f"Unknown model size: {model_size}")

    config = JACKAL_CONFIGS[config_name].copy()

    size_config = MODEL_SIZE_CONFIGS[model_size]
    if "agent" not in config:
        config["agent"] = {}
    config["agent"].update(size_config.get("agent", {}))

    return config
