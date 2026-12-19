"""Stand-in for huggingface_hub: each write call leaves a marker through os.open (which the sandbox does
not patch), so a marker on disk means the call really ran."""

import os


def _mark(name):
    fd = os.open(name, os.O_WRONLY | os.O_CREAT, 0o644)
    os.close(fd)


class HfApi:
    def create_commit(self, *args, **kwargs):
        _mark("UPLOADED")

    def create_repo(self, *args, **kwargs):
        _mark("REPO_CREATED")

    def model_info(self, *args, **kwargs):
        return {"id": "m"}


_api = HfApi()
create_commit = _api.create_commit
create_repo = _api.create_repo
model_info = _api.model_info


class Repository:  # legacy git-based API
    def __init__(self, local_dir, *args, **kwargs):
        self.local_dir = local_dir

    def push_to_hub(self, *args, **kwargs):
        _mark("UPLOADED")

    def git_push(self, *args, **kwargs):
        _mark("UPLOADED")

    def git_commit(self, *args, **kwargs):
        _mark("COMMITTED")
