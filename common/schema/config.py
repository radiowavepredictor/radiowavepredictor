import uuid
from pydantic import BaseModel,Field
from typing import Type
from keras.layers import Layer
from keras.optimizers import Optimizer
from pathlib import Path

from common.registory import RNN_CLASS_MAP,OPTIMIZER_MAP,RNNType,OptimizerType

class ModelConfig(BaseModel):     #TODO 後でmodelconfigに変更
    model_config={'frozen':True}


    optimizer_type:OptimizerType
    in_features:int
    out_steps_num:int
    input_len:int
    batch_size:int
    predict_batch_size:int
    epochs:int
    learning_rate:float
    patience:int

        
    @property
    def optimizer_class(self) -> Type[Optimizer]:
        return OPTIMIZER_MAP[self.optimizer_type.value]



class RnnConfig(ModelConfig):
     rnn_type:RNNType
     hidden_nums:list [int]

     @property
     def rnn_class(self) -> Layer:
        return RNN_CLASS_MAP[self.rnn_type.value]



class TransformerConfig(ModelConfig):
    d_model:int
    num_heads:int
    key_dim:int



class SaveConfig(BaseModel):
    model_config={'frozen':True}
    
    plot_start:int
    plot_range:int
    
    base_dir:str
    experiment_name:str
    run_name: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    use_mlflow:bool

    recursive_num:int

    @property
    def artifacts_dir(self) -> Path:
        return Path(self.base_dir) / self.experiment_name / self.run_name / "artifacts"

