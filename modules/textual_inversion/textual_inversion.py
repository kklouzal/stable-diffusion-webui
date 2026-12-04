import os
import threading
from collections import namedtuple
from contextlib import closing, contextmanager

import torch
import tqdm
import html
import datetime
import csv
import safetensors.torch

import numpy as np
from PIL import Image, PngImagePlugin

from modules import shared, devices, sd_hijack, sd_models, images, sd_samplers, sd_hijack_checkpoint, errors, hashes, cache, openclaw_cache_epochs
import modules.textual_inversion.dataset
from modules.textual_inversion.learn_schedule import LearnRateScheduler

from modules.textual_inversion.image_embedding import embedding_to_b64, embedding_from_b64, insert_image_data_embed, extract_image_data_embed, caption_image_overlay
from modules.textual_inversion.saving_settings import save_settings_to_file


TextualInversionTemplate = namedtuple("TextualInversionTemplate", ["name", "path"])
textual_inversion_templates = {}


class EmbeddingSourceChanged(RuntimeError):
    """The file revision no longer identifies the embedding being staged."""


def _check_embedding_source(path, source_key):
    if source_key[1] is None or cache.file_cache_key(path) != source_key:
        raise EmbeddingSourceChanged(f"Embedding source changed while reading {path}")


def list_textual_inversion_templates():
    textual_inversion_templates.clear()

    for root, _, fns in os.walk(shared.cmd_opts.textual_inversion_templates_dir):
        for fn in fns:
            path = os.path.join(root, fn)

            textual_inversion_templates[fn] = TextualInversionTemplate(fn, path)

    return textual_inversion_templates


class Embedding:
    def __init__(self, vec, name, step=None):
        self.vec = vec
        self.name = name
        self.step = step
        self.shape = None
        self.vectors = 0
        self.cached_checksum = None
        self.sd_checkpoint = None
        self.sd_checkpoint_name = None
        self.optimizer_state_dict = None
        self.filename = None
        self.file_revision = None  # cache.file_cache_key revision of `filename` when it was loaded
        self.hash = None
        self.shorthash = None

    def save(self, filename):
        embedding_data = {
            "string_to_token": {"*": 265},
            "string_to_param": {"*": self.vec},
            "name": self.name,
            "step": self.step,
            "sd_checkpoint": self.sd_checkpoint,
            "sd_checkpoint_name": self.sd_checkpoint_name,
        }

        torch.save(embedding_data, filename)

        if shared.opts.save_optimizer_state and self.optimizer_state_dict is not None:
            optimizer_saved_dict = {
                'hash': self.checksum(),
                'optimizer_state_dict': self.optimizer_state_dict,
            }
            torch.save(optimizer_saved_dict, f"{filename}.optim")

    def checksum(self):
        if self.cached_checksum is not None:
            return self.cached_checksum

        def const_hash(a):
            r = 0
            for v in a:
                r = (r * 281 ^ int(v) * 997) & 0xFFFFFFFF
            return r

        self.cached_checksum = f'{const_hash(self.vec.reshape(-1) * 100) & 0xffff:04x}'
        return self.cached_checksum

    def set_hash(self, v):
        self.hash = v
        self.shorthash = self.hash[0:12]


class DirWithTextualInversionEmbeddings:
    def __init__(self, path):
        self.path = path
        self.signature = None
        """tree_signature() of the loaded contents; None before the first load or while the directory is missing"""

    def tree_signature(self):
        """Revisions (cache.file_cache_key) of the directory and of every folder and file below it, in the sorted walk
        order load_from_dir uses; None when the directory does not exist. Adding, removing, renaming or rewriting an
        embedding in any subfolder changes it; the top directory's mtime only changed for its direct entries."""
        if not os.path.isdir(self.path):
            return None

        entries = []
        for root, dirs, fns in os.walk(self.path, followlinks=True):
            dirs.sort()
            entries.append(cache.file_cache_key(root))
            entries.extend(cache.file_cache_key(os.path.join(root, fn)) for fn in sorted(fns))
        return tuple(entries)


class EmbeddingDatabase:
    def __init__(self):
        self.ids_lookup = {}
        self.word_embeddings = {}
        self.skipped_embeddings = {}
        self.expected_shape = -1
        self.embedding_dirs = {}
        self.image_embedding_cache = cache.cache('image-embedding')
        self._publication_lock = threading.RLock()

    def add_embedding_dir(self, path):
        self.embedding_dirs[path] = DirWithTextualInversionEmbeddings(path)

    def register_embedding(self, embedding, model):
        return self.register_embedding_by_name(embedding, model, embedding.name)

    def register_embedding_by_name(self, embedding, model, name):
        ids = model.cond_stage_model.tokenize([name])[0]
        first_id = ids[0]
        if first_id not in self.ids_lookup:
            self.ids_lookup[first_id] = []
        if name in self.word_embeddings:
            # remove old one from the lookup list
            lookup = [x for x in self.ids_lookup[first_id] if x[1].name!=name]
        else:
            lookup = self.ids_lookup[first_id]
        if embedding is not None:
            lookup += [(ids, embedding)]
        self.ids_lookup[first_id] = sorted(lookup, key=lambda x: len(x[0]), reverse=True)
        if embedding is None:
            # unregister embedding with specified name
            if name in self.word_embeddings:
                del self.word_embeddings[name]
            if len(self.ids_lookup[first_id])==0:
                del self.ids_lookup[first_id]
            return None
        self.word_embeddings[name] = embedding
        return embedding

    def get_expected_shape(self):
        vec = shared.sd_model.cond_stage_model.encode_embedding_init_text(",", 1)
        return vec.shape[1]

    def read_embedding_from_image(self, path, name, revision):
        try:
            # Keyed by the file revision (cache.file_cache_key): mtime alone keeps a same-mtime replacement (cp -p).
            semantic_key = (os.path.realpath(path), revision)

            if (cache_embedding := self.image_embedding_cache.get(path)) and revision is not None and revision == cache_embedding.get('revision'):
                openclaw_cache_epochs.observe("E07", "hit", reason="cache_hit", semantic_key=semantic_key)
                return cache_embedding.get('data', None), cache_embedding.get('name', None)

            openclaw_cache_epochs.observe("E07", "miss", reason="dependency_changed" if cache_embedding else "cache_miss", semantic_key=semantic_key)
            embed_image = Image.open(path)
            if hasattr(embed_image, 'text') and 'sd-ti-embedding' in embed_image.text:
                data = embedding_from_b64(embed_image.text['sd-ti-embedding'])
                name = data.get('name', name)
            elif data := extract_image_data_embed(embed_image):
                name = data.get('name', name)

            if data is None or shared.opts.textual_inversion_image_embedding_data_cache:
                # data of image embeddings only will be cached if the option textual_inversion_image_embedding_data_cache is enabled
                # results of images that are not embeddings will allways be cached to reduce unnecessary future disk reads
                self.image_embedding_cache[path] = {'data': data, 'name': None if data is None else name, 'revision': revision}
                openclaw_cache_epochs.observe("E07", "publish", reason="published", semantic_key=semantic_key)

            return data, name
        except Exception:
            errors.report(f"Error loading embedding {path}", exc_info=True)
        return None, None

    def load_from_file(self, path, filename):
        name, ext = os.path.splitext(filename)
        ext = ext.upper()
        source_key = cache.file_cache_key(path)
        image_file = ext in ('.PNG', '.WEBP', '.JXL', '.AVIF')
        source_may_be_mapped = ext == '.SAFETENSORS'
        embedding = None
        try:
            if image_file:
                _, second_ext = os.path.splitext(name)
                if second_ext.upper() == '.PREVIEW':
                    return

                data, name = self.read_embedding_from_image(path, name, source_key[1])
            elif ext in ('.BIN', '.PT'):
                data = torch.load(path, map_location="cpu")
            elif source_may_be_mapped:
                data = safetensors.torch.load_file(path, device="cpu")
            else:
                return

            if data is not None:
                embedding = create_embedding_from_data(
                    data, name, filename=filename, filepath=path, source_may_be_mapped=source_may_be_mapped,
                )
        except Exception:
            _check_embedding_source(path, source_key)
            raise

        # Both the vector copy and the separately read hash must describe this revision.
        _check_embedding_source(path, source_key)
        if embedding is None:
            if not image_file:
                print(f"Unable to load Textual inversion embedding due to data issue: '{name}'.")
            return

        embedding.file_revision = source_key[1]
        fits = self.expected_shape == -1 or self.expected_shape == embedding.shape
        # A skipped embedding (another model's shape) never blocks one that fits: the fitting one replaces it.
        duplicate = self.word_embeddings.get(name) or (None if fits else self.skipped_embeddings.get(name))
        if duplicate is not None:
            # Files load in a sorted walk, so the same file wins on every load.
            errors.report(f"Textual inversion embedding {path} is not loaded: {duplicate.filename} has the same name '{name}'")
            return

        if fits:
            self.skipped_embeddings.pop(name, None)
            self.register_embedding(embedding, shared.sd_model)
        else:
            self.skipped_embeddings[name] = embedding

    def load_from_dir(self, embdir):
        if not os.path.isdir(embdir.path):
            return

        for root, dirs, fns in os.walk(embdir.path, followlinks=True):
            dirs.sort()
            for fn in sorted(fns):
                try:
                    fullfn = os.path.join(root, fn)

                    if os.stat(fullfn).st_size == 0:
                        continue

                    self.load_from_file(fullfn, fn)
                except EmbeddingSourceChanged:
                    # Abort this staged refresh without dropping the previous published snapshot.
                    raise
                except Exception:
                    errors.report(f"Error loading embedding {fn}", exc_info=True)
                    continue

    def _snapshot_signature(self):
        # The file identity matters under --no-hashing, where every hash is '': a file replaced in place by one with
        # the same shape, vector count and step must still publish (and bump textual_inversion_epoch).
        def item(embedding):
            return (
                getattr(embedding, "filename", None),
                getattr(embedding, "file_revision", None),
                getattr(embedding, "hash", None),
                getattr(embedding, "shape", None),
                getattr(embedding, "vectors", None),
                getattr(embedding, "step", None),
            )
        return (
            tuple(sorted((name, item(embedding)) for name, embedding in self.word_embeddings.items())),
            tuple(sorted((name, item(embedding)) for name, embedding in self.skipped_embeddings.items())),
            # The same files can map to different token sequences after a checkpoint switch.
            tuple(sorted((token, tuple((tuple(ids), embedding.name) for ids, embedding in entries))
                         for token, entries in self.ids_lookup.items())),
        )

    def load_textual_inversion_embeddings(self, force_reload=False):
        # Taken before any file is read, so a change made during the load shows on the next call.
        signatures = {embdir: embdir.tree_signature() for embdir in self.embedding_dirs.values()}
        if not force_reload and all(embdir.signature == signature for embdir, signature in signatures.items()):
            openclaw_cache_epochs.observe("E07", "bypass", reason="capture_skipped")
            return False

        # Build a private database and publish all lookup maps together only after
        # every non-recoverable loader operation succeeds.
        staged = EmbeddingDatabase()
        staged.embedding_dirs = self.embedding_dirs.copy()
        staged.image_embedding_cache = self.image_embedding_cache
        staged.expected_shape = self.get_expected_shape()
        for embdir in staged.embedding_dirs.values():
            staged.load_from_dir(embdir)

        new_signature = staged._snapshot_signature()

        # Global order: epoch transaction -> TI publication lock. Conditioning
        # readers hold the same outer transaction, so maps and both epochs are
        # observed as one coherent commit. Staging remains outside the lock.
        with openclaw_cache_epochs.epoch_transaction():
            old_signature = self._snapshot_signature()
            if new_signature == old_signature:
                with self._publication_lock:
                    # the loaded model can change what fits even when the folder contents produce the same maps
                    self.expected_shape = staged.expected_shape
                for embdir, signature in signatures.items():
                    embdir.signature = signature
                openclaw_cache_epochs.observe("E07", "bypass", reason="capture_skipped", semantic_key=new_signature)
                return False

            with self._publication_lock:
                self.ids_lookup, self.word_embeddings, self.skipped_embeddings = (
                    staged.ids_lookup, staged.word_embeddings, staged.skipped_embeddings
                )
                self.expected_shape = staged.expected_shape
                for embdir, signature in signatures.items():
                    embdir.signature = signature
                openclaw_cache_epochs.bump_epoch("textual_inversion_epoch", reason="textual_inversion_reloaded")
                openclaw_cache_epochs.bump_epoch("tokenizer_epoch", reason="textual_inversion_reloaded")

            openclaw_cache_epochs.observe("E07", "invalidate", reason="dependency_changed", semantic_key=new_signature)
            openclaw_cache_epochs.observe("E07", "publish", reason="published", semantic_key=new_signature)
            return True
    def find_embedding_at_position(self, tokens, offset):
        token = tokens[offset]
        possible_matches = self.ids_lookup.get(token, None)

        if possible_matches is None:
            return None, None

        for ids, embedding in possible_matches:
            if tokens[offset:offset + len(ids)] == ids:
                return embedding, len(ids)

        return None, None


def create_embedding(name, num_vectors_per_token, overwrite_old, init_text='*'):
    cond_model = shared.sd_model.cond_stage_model

    with devices.autocast():
        cond_model([""])  # will send cond model to GPU if lowvram/medvram is active

    #cond_model expects at least some text, so we provide '*' as backup.
    embedded = cond_model.encode_embedding_init_text(init_text or '*', num_vectors_per_token)
    vec = torch.zeros((num_vectors_per_token, embedded.shape[1]), device=devices.device)

    #Only copy if we provided an init_text, otherwise keep vectors as zeros
    if init_text:
        for i in range(num_vectors_per_token):
            vec[i] = embedded[i * int(embedded.shape[0]) // num_vectors_per_token]

    # Remove illegal characters from name.
    name = "".join( x for x in name if (x.isalnum() or x in "._- "))
    fn = os.path.join(shared.cmd_opts.embeddings_dir, f"{name}.pt")
    if not overwrite_old:
        assert not os.path.exists(fn), f"file {fn} already exists"

    embedding = Embedding(vec, name)
    embedding.step = 0
    embedding.save(fn)

    return fn


def create_embedding_from_data(data, name, filename='unknown embedding file', filepath=None, *, source_may_be_mapped=False):
    def embedding_vector(tensor):
        tensor = tensor.detach()
        if source_may_be_mapped and tensor.device.type == 'cpu':
            return tensor.to(devices.device, dtype=torch.float32, copy=True)
        return tensor.to(devices.device, dtype=torch.float32)

    if 'string_to_param' in data:  # textual inversion embeddings
        param_dict = data['string_to_param']
        param_dict = getattr(param_dict, '_parameters', param_dict)  # fix for torch 1.12.1 loading saved file from torch 1.11
        assert len(param_dict) == 1, 'embedding file has multiple terms in it'
        emb = next(iter(param_dict.items()))[1]
        vec = embedding_vector(emb)
        shape = vec.shape[-1]
        vectors = vec.shape[0]
    elif type(data) == dict and 'clip_g' in data and 'clip_l' in data:  # SDXL embedding
        vec = {k: embedding_vector(v) for k, v in data.items()}
        vec = {k: v.unsqueeze(0) if k in ('clip_l', 'clip_g') and v.dim() == 1 else v for k, v in vec.items()}
        # EmbeddingsWithFixes places the same number of rows into each encoder's token embeddings (768 wide for
        # clip_l, 1280 for clip_g); anything else would misplace vectors or fail inside the text encoder.
        clip_l, clip_g = vec['clip_l'], vec['clip_g']
        if clip_l.dim() != 2 or clip_g.dim() != 2 or clip_l.shape[0] != clip_g.shape[0] or (clip_l.shape[1], clip_g.shape[1]) != (768, 1280):
            raise Exception(f"{filename}: SDXL embedding needs clip_l [n, 768] and clip_g [n, 1280], got {tuple(clip_l.shape)} and {tuple(clip_g.shape)}")
        shape = clip_g.shape[-1] + clip_l.shape[-1]
        vectors = clip_g.shape[0]
    elif type(data) == dict and type(next(iter(data.values()))) == torch.Tensor:  # diffuser concepts
        assert len(data.keys()) == 1, 'embedding file has multiple terms in it'

        emb = next(iter(data.values()))
        if len(emb.shape) == 1:
            emb = emb.unsqueeze(0)
        vec = embedding_vector(emb)
        shape = vec.shape[-1]
        vectors = vec.shape[0]
    else:
        raise Exception(f"Couldn't identify {filename} as neither textual inversion embedding nor diffuser concept.")

    embedding = Embedding(vec, name)
    for key in ('step', 'sd_checkpoint', 'sd_checkpoint_name'):
        value = data.get(key)
        if source_may_be_mapped and isinstance(value, torch.Tensor) and value.device.type == 'cpu':
            value = value.clone()
        setattr(embedding, key, value)
    embedding.vectors = vectors
    embedding.shape = shape

    if filepath:
        embedding.filename = filepath
        embedding.set_hash(hashes.sha256(filepath, "textual_inversion/" + name) or '')

    return embedding


def write_loss(log_directory, filename, step, epoch_len, values):
    if shared.opts.training_write_csv_every == 0:
        return

    if step % shared.opts.training_write_csv_every != 0:
        return
    write_csv_header = False if os.path.exists(os.path.join(log_directory, filename)) else True

    with open(os.path.join(log_directory, filename), "a+", newline='') as fout:
        csv_writer = csv.DictWriter(fout, fieldnames=["step", "epoch", "epoch_step", *(values.keys())])

        if write_csv_header:
            csv_writer.writeheader()

        epoch = (step - 1) // epoch_len
        epoch_step = (step - 1) % epoch_len

        csv_writer.writerow({
            "step": step,
            "epoch": epoch,
            "epoch_step": epoch_step,
            **values,
        })

def tensorboard_setup(log_directory):
    from torch.utils.tensorboard import SummaryWriter
    os.makedirs(os.path.join(log_directory, "tensorboard"), exist_ok=True)
    return SummaryWriter(
            log_dir=os.path.join(log_directory, "tensorboard"),
            flush_secs=shared.opts.training_tensorboard_flush_every)

def tensorboard_add(tensorboard_writer, loss, global_step, step, learn_rate, epoch_num):
    tensorboard_add_scaler(tensorboard_writer, "Loss/train", loss, global_step)
    tensorboard_add_scaler(tensorboard_writer, f"Loss/train/epoch-{epoch_num}", loss, step)
    tensorboard_add_scaler(tensorboard_writer, "Learn rate/train", learn_rate, global_step)
    tensorboard_add_scaler(tensorboard_writer, f"Learn rate/train/epoch-{epoch_num}", learn_rate, step)

def tensorboard_add_scaler(tensorboard_writer, tag, value, step):
    tensorboard_writer.add_scalar(tag=tag,
        scalar_value=value, global_step=step)

def tensorboard_add_image(tensorboard_writer, tag, pil_image, step):
    # Convert a pil image to a torch tensor
    img_tensor = torch.as_tensor(np.array(pil_image, copy=True))
    img_tensor = img_tensor.view(pil_image.size[1], pil_image.size[0],
        len(pil_image.getbands()))
    img_tensor = img_tensor.permute((2, 0, 1))

    tensorboard_writer.add_image(tag, img_tensor, global_step=step)

def validate_train_inputs(model_name, learn_rate, batch_size, gradient_step, data_root, template_file, template_filename, steps, save_model_every, create_image_every, log_directory, name="embedding"):
    assert model_name, f"{name} not selected"
    assert learn_rate, "Learning rate is empty or 0"
    assert isinstance(batch_size, int), "Batch size must be integer"
    assert batch_size > 0, "Batch size must be positive"
    assert isinstance(gradient_step, int), "Gradient accumulation step must be integer"
    assert gradient_step > 0, "Gradient accumulation step must be positive"
    assert data_root, "Dataset directory is empty"
    assert os.path.isdir(data_root), "Dataset directory doesn't exist"
    assert os.listdir(data_root), "Dataset directory is empty"
    assert template_filename, "Prompt template file not selected"
    assert template_file, f"Prompt template file {template_filename} not found"
    assert os.path.isfile(template_file.path), f"Prompt template file {template_filename} doesn't exist"
    assert steps, "Max steps is empty or 0"
    assert isinstance(steps, int), "Max steps must be integer"
    assert steps > 0, "Max steps must be positive"
    assert isinstance(save_model_every, int), "Save {name} must be integer"
    assert save_model_every >= 0, "Save {name} must be positive or 0"
    assert isinstance(create_image_every, int), "Create image must be integer"
    assert create_image_every >= 0, "Create image must be positive or 0"
    if save_model_every or create_image_every:
        assert log_directory, "Log directory is empty"


def apply_txt2img_preview_params(p, preview_prompt, preview_negative_prompt, preview_steps, preview_sampler_name, preview_cfg_scale, preview_seed, preview_width, preview_height):
    p.prompt = preview_prompt
    p.negative_prompt = preview_negative_prompt
    p.steps = preview_steps
    p.sampler_name = sd_samplers.samplers_map[preview_sampler_name.lower()]
    p.cfg_scale = preview_cfg_scale
    p.seed = preview_seed
    p.width = preview_width
    p.height = preview_height


def make_training_dir(log_directory, subdir, enabled):
    """Create and return log_directory/subdir, or return None when that training output is disabled."""
    if not enabled:
        return None

    path = os.path.join(log_directory, subdir)
    os.makedirs(path, exist_ok=True)
    return path


def make_grad_clipper(clip_grad_mode, clip_grad_value, steps, initial_step):
    """Return (clip function, schedule of its clip value), or (None, None) when gradient clipping is off."""
    clip_grad = torch.nn.utils.clip_grad_value_ if clip_grad_mode == "value" else \
        torch.nn.utils.clip_grad_norm_ if clip_grad_mode == "norm" else \
        None
    if not clip_grad:
        return None, None

    return clip_grad, LearnRateScheduler(clip_grad_value, steps, initial_step, verbose=False)


def epoch_geometry(ds):
    """Return (gradient_step, steps_per_epoch, batches_per_epoch) of a PersonalizedBase dataset.

    One optimizer step consumes batch_size * gradient_step images. An epoch stops after its last full gradient
    accumulation window (batches_per_epoch batches), which works as drop_last for gradient accumulation.
    """
    batches = len(ds) // ds.batch_size
    return ds.gradient_step, batches // ds.gradient_step, batches - batches % ds.gradient_step


def training_batches(dl, trained, optimizer, scheduler, clip_grad_sched, steps, initial_step, gradient_step, batches_per_epoch):
    """Yield (j, batch) for every training batch, j counting the batches of the current epoch.

    The caller runs one optimizer step every gradient_step batches and advances trained.step. Before each batch this
    applies the learning-rate schedule (and the clip-value schedule, when clipping) for trained.step. Iteration ends
    when the learning-rate schedule is finished or the job is interrupted; either way the caller saves the result.
    """
    for _ in range((steps - initial_step) * gradient_step):
        if scheduler.finished or shared.state.interrupted:
            return
        for j, batch in enumerate(dl):
            # works as a drop_last=True for gradient accumulation
            if j == batches_per_epoch:
                break
            scheduler.apply(optimizer, trained.step)
            if scheduler.finished or shared.state.interrupted:
                return
            if clip_grad_sched is not None:
                clip_grad_sched.step(trained.step)

            yield j, batch


@contextmanager
def training_session(error_message, unload, offloaded_models, network=None):
    """Hold the process-wide state of one training run and restore it however the run ends.

    With `unload`, `offloaded_models` move to the CPU and live previews pause (parallel_processing_allowed). `network`
    (a Hypernetwork) is in train mode for the run, and gradient checkpointing is on. A failure is reported and
    re-raised, so the API answers with the error and the caller skips its final save.
    """
    old_parallel_processing_allowed = shared.parallel_processing_allowed
    try:
        if unload:
            shared.parallel_processing_allowed = False
            for model in offloaded_models:
                model.to(devices.cpu)
        if network is not None:
            network.train()
        sd_hijack_checkpoint.add()
        yield
    except Exception:
        errors.report(error_message, exc_info=True)
        raise
    finally:
        if network is not None:
            network.eval()
        sd_hijack_checkpoint.remove()
        for model in offloaded_models:
            model.to(devices.device)
        shared.parallel_processing_allowed = old_parallel_processing_allowed


def render_training_preview(batch, *, p_kwargs, txt2img_preview, training_width, training_height, unload, offloaded_models, images_dir, forced_filename, tensorboard_writer, epoch_num, step, training_hypernetwork=None):
    """Generate, show and save one training preview; return (image or None, text naming the saved image).

    `txt2img_preview` holds the preview arguments of apply_txt2img_preview_params, or is None to preview the batch
    prompt at the training size. The preview reseeds the global torch RNG; the CPU and CUDA RNG states are restored
    afterwards so the training noise does not repeat after every preview.
    """
    from modules import processing

    last_saved_image = os.path.join(images_dir, forced_filename)
    rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        for model in offloaded_models:
            model.to(devices.device)

        p = processing.StableDiffusionProcessingTxt2Img(sd_model=shared.sd_model, do_not_save_grid=True, do_not_save_samples=True, **p_kwargs)

        p._training_preview_hypernetwork = training_hypernetwork
        if txt2img_preview is not None:
            apply_txt2img_preview_params(p, *txt2img_preview)
        else:
            p.prompt = batch.cond_text[0]
            p.steps = 20
            p.width = training_width
            p.height = training_height

        preview_text = p.prompt

        with closing(p):
            processed = processing.process_images(p)
            image = processed.images[0] if len(processed.images) > 0 else None

        if unload:
            for model in offloaded_models:
                model.to(devices.cpu)
    finally:
        torch.set_rng_state(rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)

    if image is not None:
        shared.state.assign_current_image(image)

        last_saved_image, _ = images.save_image(image, images_dir, "", p.seed, p.prompt, shared.opts.samples_format, processed.infotexts[0], p=p, forced_filename=forced_filename, save_to_dirs=False)
        last_saved_image += f", prompt: {preview_text}"

        if tensorboard_writer is not None and shared.opts.training_tensorboard_save_images:
            tensorboard_add_image(tensorboard_writer, f"Validation at epoch {epoch_num}", image, step)

    return image, last_saved_image


def training_textinfo(loss_step, steps_done, prompt, saved_kind, last_saved_file, last_saved_image):
    return f"""
<p>
Loss: {loss_step:.7f}<br/>
Step: {steps_done}<br/>
Last prompt: {html.escape(prompt)}<br/>
Last saved {saved_kind}: {html.escape(last_saved_file)}<br/>
Last saved image: {html.escape(last_saved_image)}<br/>
</p>
"""


def train_embedding(id_task, embedding_name, learn_rate, batch_size, gradient_step, data_root, log_directory, training_width, training_height, varsize, steps, clip_grad_mode, clip_grad_value, shuffle_tags, tag_drop_out, latent_sampling_method, use_weight, create_image_every, save_embedding_every, template_filename, save_image_with_stored_embedding, preview_from_txt2img, preview_prompt, preview_negative_prompt, preview_steps, preview_sampler_name, preview_cfg_scale, preview_seed, preview_width, preview_height):
    from modules import processing

    save_embedding_every = save_embedding_every or 0
    create_image_every = create_image_every or 0
    template_file = textual_inversion_templates.get(template_filename, None)
    validate_train_inputs(embedding_name, learn_rate, batch_size, gradient_step, data_root, template_file, template_filename, steps, save_embedding_every, create_image_every, log_directory, name="embedding")
    template_file = template_file.path

    shared.state.job = "train-embedding"
    shared.state.textinfo = "Initializing textual inversion training..."
    shared.state.job_count = steps

    filename = os.path.join(shared.cmd_opts.embeddings_dir, f'{embedding_name}.pt')

    log_directory = os.path.join(log_directory, datetime.datetime.now().strftime("%Y-%m-%d"), embedding_name)
    unload = shared.opts.unload_models_when_training
    embedding_dir = make_training_dir(log_directory, "embeddings", save_embedding_every > 0)
    images_dir = make_training_dir(log_directory, "images", create_image_every > 0)
    images_embeds_dir = make_training_dir(log_directory, "image_embeddings", create_image_every > 0 and save_image_with_stored_embedding)

    hijack = sd_hijack.model_hijack

    embedding = hijack.embedding_db.word_embeddings[embedding_name]
    checkpoint = sd_models.select_checkpoint()

    initial_step = embedding.step or 0
    if initial_step >= steps:
        shared.state.textinfo = "Model has already been trained beyond specified max steps"
        return embedding, filename

    scheduler = LearnRateScheduler(learn_rate, steps, initial_step)
    clip_grad, clip_grad_sched = make_grad_clipper(clip_grad_mode, clip_grad_value, steps, initial_step)
    # dataset loading may take a while, so input validations and early returns should be done before this
    shared.state.textinfo = f"Preparing dataset from {html.escape(data_root)}..."

    tensorboard_writer = None
    if shared.opts.training_enable_tensorboard:
        try:
            tensorboard_writer = tensorboard_setup(log_directory)
        except ImportError:
            errors.report("Error initializing tensorboard", exc_info=True)

    pin_memory = shared.opts.pin_memory

    ds = modules.textual_inversion.dataset.PersonalizedBase(data_root=data_root, width=training_width, height=training_height, repeats=shared.opts.training_image_repeats_per_epoch, placeholder_token=embedding_name, model=shared.sd_model, cond_model=shared.sd_model.cond_stage_model, device=devices.device, template_file=template_file, batch_size=batch_size, gradient_step=gradient_step, shuffle_tags=shuffle_tags, tag_drop_out=tag_drop_out, latent_sampling_method=latent_sampling_method, varsize=varsize, use_weight=use_weight)

    if shared.opts.save_training_settings_to_txt:
        save_settings_to_file(log_directory, {**dict(model_name=checkpoint.model_name, model_hash=checkpoint.shorthash, num_of_dataset_images=len(ds), num_vectors_per_token=len(embedding.vec)), **locals()})

    latent_sampling_method = ds.latent_sampling_method

    dl = modules.textual_inversion.dataset.PersonalizedDataLoader(ds, latent_sampling_method=latent_sampling_method, batch_size=ds.batch_size, pin_memory=pin_memory)

    txt2img_preview = (preview_prompt, preview_negative_prompt, preview_steps, preview_sampler_name, preview_cfg_scale, preview_seed, preview_width, preview_height) if preview_from_txt2img else None
    offloaded_models = [shared.sd_model.first_stage_model]

    with training_session("Error training embedding", unload, offloaded_models):
        embedding.vec.requires_grad = True
        optimizer = torch.optim.AdamW([embedding.vec], lr=scheduler.learn_rate, weight_decay=0.0)
        if shared.opts.save_optimizer_state:
            optimizer_state_dict = None
            if os.path.exists(f"{filename}.optim"):
                optimizer_saved_dict = torch.load(f"{filename}.optim", map_location='cpu')
                if embedding.checksum() == optimizer_saved_dict.get('hash', None):
                    optimizer_state_dict = optimizer_saved_dict.get('optimizer_state_dict', None)

            if optimizer_state_dict is not None:
                optimizer.load_state_dict(optimizer_state_dict)
                print("Loaded existing optimizer from checkpoint")
            else:
                print("No saved optimizer exists in checkpoint")

        scaler = torch.amp.GradScaler("cuda")

        gradient_step, steps_per_epoch, batches_per_epoch = epoch_geometry(ds)
        loss_step = 0
        _loss_step = 0 #internal

        last_saved_file = "<none>"
        last_saved_image = "<none>"
        embedding_yet_to_be_embedded = False

        is_training_inpainting_model = shared.sd_model.model.conditioning_key in {'hybrid', 'concat'}
        img_c = None

        with tqdm.tqdm(total=steps - initial_step, leave=False) as pbar:
            for j, batch in training_batches(dl, embedding, optimizer, scheduler, clip_grad_sched, steps, initial_step, gradient_step, batches_per_epoch):
                with devices.autocast():
                    x = batch.latent_sample.to(devices.device, non_blocking=pin_memory)
                    if use_weight:
                        w = batch.weight.to(devices.device, non_blocking=pin_memory)
                    c = shared.sd_model.cond_stage_model(batch.cond_text)

                    if is_training_inpainting_model:
                        if img_c is None:
                            img_c = processing.txt2img_image_conditioning(shared.sd_model, c, training_width, training_height)

                        cond = {"c_concat": [img_c], "c_crossattn": [c]}
                    else:
                        cond = c

                    if use_weight:
                        loss = shared.sd_model.weighted_forward(x, cond, w)[0] / gradient_step
                        del w
                    else:
                        loss = shared.sd_model.forward(x, cond)[0] / gradient_step
                    del x

                    _loss_step += loss.item()
                scaler.scale(loss).backward()

                # go back until we reach gradient accumulation steps
                if (j + 1) % gradient_step != 0:
                    continue

                if clip_grad:
                    clip_grad(embedding.vec, clip_grad_sched.learn_rate)

                scaler.step(optimizer)
                scaler.update()
                embedding.step += 1
                pbar.update()
                optimizer.zero_grad(set_to_none=True)
                loss_step = _loss_step
                _loss_step = 0

                steps_done = embedding.step + 1

                epoch_num = embedding.step // steps_per_epoch
                epoch_step = embedding.step % steps_per_epoch

                description = f"Training textual inversion [Epoch {epoch_num}: {epoch_step+1}/{steps_per_epoch}] loss: {loss_step:.7f}"
                pbar.set_description(description)
                if embedding_dir is not None and steps_done % save_embedding_every == 0:
                    # Before saving, change name to match current checkpoint.
                    embedding_name_every = f'{embedding_name}-{steps_done}'
                    last_saved_file = os.path.join(embedding_dir, f'{embedding_name_every}.pt')
                    save_embedding(embedding, optimizer, checkpoint, embedding_name_every, last_saved_file)
                    embedding_yet_to_be_embedded = True

                write_loss(log_directory, "textual_inversion_loss.csv", embedding.step, steps_per_epoch, {
                    "loss": f"{loss_step:.7f}",
                    "learn_rate": scheduler.learn_rate
                })

                if images_dir is not None and steps_done % create_image_every == 0:
                    image, last_saved_image = render_training_preview(
                        batch, p_kwargs={"do_not_reload_embeddings": True}, txt2img_preview=txt2img_preview, training_width=training_width, training_height=training_height,
                        unload=unload, offloaded_models=offloaded_models, images_dir=images_dir, forced_filename=f'{embedding_name}-{steps_done}',
                        tensorboard_writer=tensorboard_writer, epoch_num=epoch_num, step=embedding.step,
                    )

                    if save_image_with_stored_embedding and os.path.exists(last_saved_file) and embedding_yet_to_be_embedded:

                        last_saved_image_chunks = os.path.join(images_embeds_dir, f'{embedding_name}-{steps_done}.png')

                        info = PngImagePlugin.PngInfo()
                        data = torch.load(last_saved_file)
                        info.add_text("sd-ti-embedding", embedding_to_b64(data))

                        title = f"<{data.get('name', '???')}>"

                        try:
                            vectorSize = list(data['string_to_param'].values())[0].shape[0]
                        except Exception:
                            vectorSize = '?'

                        checkpoint = sd_models.select_checkpoint()
                        footer_left = checkpoint.model_name
                        footer_mid = f'[{checkpoint.shorthash}]'
                        footer_right = f'{vectorSize}v {steps_done}s'

                        captioned_image = caption_image_overlay(image, title, footer_left, footer_mid, footer_right)
                        captioned_image = insert_image_data_embed(captioned_image, data)

                        captioned_image.save(last_saved_image_chunks, "PNG", pnginfo=info)
                        embedding_yet_to_be_embedded = False

                shared.state.job_no = embedding.step
                shared.state.textinfo = training_textinfo(loss_step, steps_done, batch.cond_text[0], "embedding", last_saved_file, last_saved_image)

        save_embedding(embedding, optimizer, checkpoint, embedding_name, filename)

    return embedding, filename


def save_with_identity(trained, checkpoint, name, filename, **attributes):
    """Save an Embedding or Hypernetwork as `name` trained on `checkpoint`, setting any extra `attributes` too.

    The identity stays set after a successful save; a failed save restores the previous values and re-raises.
    """
    identity = {"sd_checkpoint": checkpoint.shorthash, "sd_checkpoint_name": checkpoint.model_name, "name": name, **attributes}
    old_identity = {key: getattr(trained, key) for key in identity}
    try:
        for key, value in identity.items():
            setattr(trained, key, value)
        trained.save(filename)
    except BaseException:
        for key, value in old_identity.items():
            setattr(trained, key, value)
        raise


def save_embedding(embedding, optimizer, checkpoint, embedding_name, filename):
    embedding.optimizer_state_dict = optimizer.state_dict()
    save_with_identity(embedding, checkpoint, embedding_name, filename, cached_checksum=None)
