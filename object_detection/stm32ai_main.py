"""Entrada exclusiva de treino PyTorch, utilizando a API e o parser originais da ST."""
import os
import sys
from pathlib import Path
import random

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS','0')
os.environ.setdefault('HYDRA_FULL_ERROR','1')

# O parser e common da ST ainda usam TensorFlow; deixe a GPU para PyTorch.
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
import torch
import hydra
import mlflow
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

@hydra.main(version_base=None,config_path='.',config_name='user_config_training')
def main(raw: DictConfig):
    if raw.get('operation_mode')!='training' or raw.model.get('framework')!='torch':
        raise ValueError('Esta versão suporta apenas operation_mode: training e model.framework: torch')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA indisponível. Ative GPU no Colab.')
    from api.api import get_model,get_dataloaders,get_trainer
    from object_detection.tf.src.utils import get_config
    from common.utils import mlflow_ini,log_to_file
    from object_detection.pt.src.utils.yolod import configure_module,configure_nccl,configure_omp,init_distributed_mode
    cfg=get_config(raw)
    cfg.output_dir=HydraConfig.get().runtime.output_dir
    Path(cfg.output_dir).mkdir(parents=True,exist_ok=True)
    cfg.device='cuda'
    seed=cfg.general.global_seed
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic=True
    configure_module(); configure_nccl(); configure_omp(); init_distributed_mode()
    torch.backends.cudnn.benchmark=True
    print('GPU:',torch.cuda.get_device_name(0),flush=True)
    try:
        mlflow_ini(cfg)
        log_to_file(cfg.output_dir,'operation_mode: training')
        Path(cfg.output_dir,cfg.general.saved_models_dir).mkdir(parents=True,exist_ok=True)
        model=get_model(cfg=cfg)
        dataloaders=get_dataloaders(cfg=cfg)
        trainer=get_trainer(cfg=cfg,model=model,dataloaders=dataloaders)
        trainer.train()
        log_to_file(cfg.output_dir,'operation finished: training')
    finally:
        mlflow.end_run()

if __name__=='__main__': main()
