from inference_lab.backends.base import InferenceBackend


class VLLMBackend(InferenceBackend):

    def start(self, config):
        pass

    def generate(self, requests):
        pass

    def get_metrics(self):
        pass

    def shutdown(self):
        pass