class CometMLWriter:
    """Track scalar metrics and listen to real and generated speech in Comet."""

    def __init__(
        self, project_config, project_name, workspace, run_name, run_id, mode, save_dir
    ):
        import comet_ml

        resume = project_config["trainer"]["resume_from"] is not None
        options = {
            "experiment_key": run_id,
            "project_name": project_name,
            "workspace": workspace,
            "log_code": False,
            "log_graph": False,
            "log_env_details": False,
            "auto_output_logging": False,
            "auto_metric_logging": False,
            "auto_weight_logging": None,
            "auto_param_logging": False,
        }
        if mode == "online":
            exp_class = comet_ml.ExistingExperiment if resume else comet_ml.Experiment
        else:
            exp_class = (
                comet_ml.ExistingOfflineExperiment
                if resume
                else comet_ml.OfflineExperiment
            )
            options["offline_directory"] = str(save_dir / "comet")

        self.exp = exp_class(**options)
        self.exp.set_name(run_name)
        self.exp.log_parameters(project_config)
        self.step = 0
        self.mode = "train"

    def set_step(self, step, mode="train"):
        self.mode = mode
        self.step = step

    def add_scalars(self, scalars):
        self.exp.log_metrics(
            {f"{key}_{self.mode}": value for key, value in scalars.items()},
            step=self.step,
        )

    def add_audio(self, audio_name, audio, sample_rate):
        audio = audio.detach().cpu().numpy().T
        self.exp.log_audio(
            file_name=f"{audio_name}_{self.mode}",
            audio_data=audio,
            sample_rate=sample_rate,
            step=self.step,
        )

    def close(self):
        self.exp.end()
