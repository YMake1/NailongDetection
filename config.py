class Config:
    def __init__(self):
        self.models = {
            "ResNet50": {
                "batch_size": 128,
                "epochs": 100,
                "learning_rate": 0.002,
                "sobel": False,
                "accumulation_steps": 1
            },
            "ResNet50SE": {
                "batch_size": 64,
                "epochs": 100,
                "learning_rate": 0.03,
                "sobel": True,
                "accumulation_steps": 3
            },
            "ResNeSt50": {
                "batch_size": 64,
                "epochs": 100,
                "learning_rate": 0.001,
                "sobel": False,
                "accumulation_steps": 2
            }
        }
    def get_model_config(self, model_name):
        model_name = model_name.lower()
        model_name_map = {k.lower(): k for k in self.models}
        if model_name in model_name_map:
            return self.models[model_name_map[model_name]]
        else:
            raise ValueError(f"Configuration for model {model_name} not found.")
