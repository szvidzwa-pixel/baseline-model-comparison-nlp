from baseline_nlp.config import load_config


def test_load_config_defaults():
    config = load_config()
    assert config.random_seed == 42
    assert config.dataset_path.name == "sms_spam_dataset.csv"
    assert config.selection_metric == "f1"
