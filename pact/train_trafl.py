"""train_trafl.py — TraFL training entrypoint (mirror of train_pact.py with TraFLTrainer/TraFLConfig).
   accelerate launch --config_file accelerate_ddp16.yaml train_trafl.py --config train9_trafl-gsm256.yaml"""
from trl import TrlParser, ModelConfig
from trl.trainer.utils import get_peft_config
from peft import prepare_model_for_kbit_training

from trafl_trainer import TraFLTrainer
from trafl_config import TraFLConfig
from utils import set_random_seed, get_model_and_tokenizer, get_dataset, get_reward_functions


def main(cfg, model_config):
    set_random_seed(cfg.seed)
    model, tokenizer = get_model_and_tokenizer(model_config)
    if cfg.activation_checkpointing_strategy:
        model.model.set_activation_checkpointing(cfg.activation_checkpointing_strategy)
    if model_config.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    dataset = get_dataset(cfg, tokenizer)
    reward_functions = get_reward_functions(cfg)
    trainer = TraFLTrainer(model=model, reward_funcs=reward_functions, args=cfg, train_dataset=dataset, processing_class=tokenizer,
                           peft_config=get_peft_config(model_config))
    from ckpt_callbacks import KeepMilestoneCheckpoints, PeakMemory
    trainer.add_callback(KeepMilestoneCheckpoints(getattr(trainer.args, "keep_ckpt_every", 0), getattr(trainer.args, "keep_ckpt_from", 0)))
    trainer.add_callback(PeakMemory())
    if getattr(trainer.args, "deadline_checkpoint", False):
        from ckpt_callbacks import DeadlineCheckpoint
        trainer.add_callback(DeadlineCheckpoint(margin_s=getattr(trainer.args, "deadline_margin_s", 120.0)))
    resume = cfg.resume_from_checkpoint
    if isinstance(resume, str) and resume.lower() == "true":
        resume = True
    trainer.train(resume_from_checkpoint=resume)


if __name__ == "__main__":
    import sys
    from legacy_keys import translate_argv
    sys.argv = translate_argv(sys.argv)  # research-era dofb_* keys -> pact_*
    parser = TrlParser((TraFLConfig, ModelConfig))
    cfg, model_config = parser.parse_args_and_config()
    main(cfg=cfg, model_config=model_config)
