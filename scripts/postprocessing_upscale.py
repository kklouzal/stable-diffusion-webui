import threading
from collections import OrderedDict

from PIL import Image

from modules import images, scripts_postprocessing, shared
from modules.upscaler import UpscalerLanczos, UpscalerNearest, UpscalerNone, scaled_size
from modules.upscaler_utils import extras_result_cache
from modules import headless_ui as gr

from modules.ui_components import FormRow, InputAccordion

upscale_cache = OrderedDict()
upscale_cache_lock = threading.RLock()


def _cached_result(image, settings, run):
    state = shared.state
    if state.interrupted or state.skipped or state.stopping_generation:
        return run()
    cache_key = (images.pixel_fingerprint(image), settings)
    with upscale_cache_lock:
        cached_image = upscale_cache.get(cache_key)
        if cached_image is not None:
            upscale_cache.move_to_end(cache_key)
            return cached_image.copy()

    result = run()
    if not (state.interrupted or state.skipped or state.stopping_generation):
        with upscale_cache_lock:
            upscale_cache[cache_key] = result.copy()
            while len(upscale_cache) > max(0, shared.opts.upscaling_max_images_in_cache):
                upscale_cache.popitem(last=False)
    return result


def limit_size_by_one_dimention(w, h, limit):
    if h > w and h > limit:
        w = limit * w // h
        h = limit
    elif w > limit:
        h = limit * h // w
        w = limit

    return int(w), int(h)


class ScriptPostprocessingUpscale(scripts_postprocessing.ScriptPostprocessing):
    name = "Upscale"
    order = 1000

    def ui(self):
        selected_tab = gr.Number(value=0, visible=False)

        with InputAccordion(True, label="Upscale", elem_id=self.elem_id_suffix("extras_upscale")) as upscale_enabled:
            with FormRow():
                extras_upscaler_1 = gr.Dropdown(label='Upscaler 1', elem_id=self.elem_id_suffix("extras_upscaler_1"), choices=[x.name for x in shared.sd_upscalers], value=shared.sd_upscalers[0].name)

            with FormRow():
                extras_upscaler_2 = gr.Dropdown(label='Upscaler 2', elem_id=self.elem_id_suffix("extras_upscaler_2"), choices=[x.name for x in shared.sd_upscalers], value=shared.sd_upscalers[0].name)
                extras_upscaler_2_visibility = gr.Slider(minimum=0.0, maximum=1.0, step=0.001, label="Upscaler 2 visibility", value=0.0, elem_id=self.elem_id_suffix("extras_upscaler_2_visibility"))

            with FormRow():
                with gr.Tabs(elem_id=self.elem_id_suffix("extras_resize_mode")):
                    with gr.TabItem('Scale by', elem_id=self.elem_id_suffix("extras_scale_by_tab")):
                        with gr.Row():
                            with gr.Column(scale=4):
                                upscaling_resize = gr.Slider(minimum=1.0, maximum=8.0, step=0.05, label="Resize", value=4, elem_id=self.elem_id_suffix("extras_upscaling_resize"))
                            with gr.Column(scale=1, min_width=160):
                                max_side_length = gr.Number(label="Max side length", value=0, elem_id=self.elem_id_suffix("extras_upscale_max_side_length"), tooltip="If any of two sides of the image ends up larger than specified, will downscale it to fit. 0 = no limit.", min_width=160, step=8, minimum=0)

                    with gr.TabItem('Scale to', elem_id=self.elem_id_suffix("extras_scale_to_tab")):
                        with FormRow():
                            with gr.Column(elem_id=self.elem_id_suffix("upscaling_column_size"), scale=4):
                                upscaling_resize_w = gr.Slider(minimum=64, maximum=8192, step=8, label="Width", value=512, elem_id=self.elem_id_suffix("extras_upscaling_resize_w"))
                                upscaling_resize_h = gr.Slider(minimum=64, maximum=8192, step=8, label="Height", value=512, elem_id=self.elem_id_suffix("extras_upscaling_resize_h"))
                            with gr.Column(elem_id=self.elem_id_suffix("upscaling_dimensions_row"), scale=1, elem_classes="dimensions-tools"):
                                upscaling_crop = gr.Checkbox(label='Crop to fit', value=True, elem_id=self.elem_id_suffix("extras_upscaling_crop"))

        return {
            "upscale_enabled": upscale_enabled,
            "upscale_mode": selected_tab,
            "upscale_by": upscaling_resize,
            "max_side_length": max_side_length,
            "upscale_to_width": upscaling_resize_w,
            "upscale_to_height": upscaling_resize_h,
            "upscale_crop": upscaling_crop,
            "upscaler_1_name": extras_upscaler_1,
            "upscaler_2_name": extras_upscaler_2,
            "upscaler_2_visibility": extras_upscaler_2_visibility,
        }

    def upscale(self, image, info, upscaler, upscale_mode, upscale_by, max_side_length, upscale_to_width, upscale_to_height, upscale_crop):
        if upscale_mode == 1:
            upscale_by = max(upscale_to_width/image.width, upscale_to_height/image.height)
            info["Postprocess upscale to"] = f"{upscale_to_width}x{upscale_to_height}"
        else:
            info["Postprocess upscale by"] = upscale_by
            if max_side_length != 0 and max(*image.size)*upscale_by > max_side_length:
                upscale_mode = 1
                upscale_crop = False
                upscale_to_width, upscale_to_height = limit_size_by_one_dimention(image.width*upscale_by, image.height*upscale_by, max_side_length)
                upscale_by = max(upscale_to_width/image.width, upscale_to_height/image.height)
                info["Max side length"] = max_side_length

        target_size = None
        if upscale_mode == 1 and upscale_crop:
            # Exactly the scaled size that covers the crop box: the default size, floored to a multiple of 8, falls
            # short of other targets and would need a second resample to cover them.
            target_size = (max(upscale_to_width, scaled_size(image.width, upscale_by)), max(upscale_to_height, scaled_size(image.height, upscale_by)))

        image = self.cached_upscale(image, upscaler, (upscale_mode, upscale_by, upscale_to_width, upscale_to_height, upscale_crop), lambda: upscaler.scaler.upscale(image, upscale_by, upscaler.data_path, target_size=target_size))

        if upscale_mode == 1 and upscale_crop:
            cropped = Image.new(image.mode, (upscale_to_width, upscale_to_height))
            cropped.paste(image, box=(upscale_to_width // 2 - image.width // 2, upscale_to_height // 2 - image.height // 2))
            image = cropped
            info["Postprocess crop to"] = f"{image.width}x{image.height}"

        return image

    @staticmethod
    def cached_upscale(image, upscaler, settings, run_upscaler):
        """Reuse complete Pillow transforms and eligible model inference, bounded by the Extras image limit."""
        cache_size = max(0, shared.opts.upscaling_max_images_in_cache)
        with upscale_cache_lock:
            while len(upscale_cache) > cache_size:
                upscale_cache.popitem(last=False)
        if not cache_size:
            return run_upscaler()

        scaler_type = type(upscaler.scaler)
        if scaler_type in (UpscalerLanczos, UpscalerNearest, UpscalerNone):
            # Pillow copies the source info dictionary into the result. A hit must return this
            # input's metadata, including EXIF and ICC, even when its pixel content was seen before.
            result = _cached_result(image, (scaler_type, *settings), run_upscaler)
            if result is not image:
                result.info = image.info.copy()
            return result

        # A learned operator declares its actual model revision, precision and tile geometry at
        # inference. A plug-in whose processing depends on additional state still runs on every call.
        token = extras_result_cache.set(_cached_result)
        try:
            return run_upscaler()
        finally:
            extras_result_cache.reset(token)

    def process_firstpass(self, pp: scripts_postprocessing.PostprocessedImage, upscale_enabled=True, upscale_mode=1, upscale_by=2.0, max_side_length=0, upscale_to_width=None, upscale_to_height=None, upscale_crop=False, upscaler_1_name=None, upscaler_2_name=None, upscaler_2_visibility=0.0):
        if upscale_mode == 1:
            pp.shared.target_width = upscale_to_width
            pp.shared.target_height = upscale_to_height
        else:
            pp.shared.target_width = scaled_size(pp.image.width, upscale_by)
            pp.shared.target_height = scaled_size(pp.image.height, upscale_by)

            if max_side_length != 0:  # 0 = no limit; limit_size_by_one_dimention(w, h, 0) would return (0, 0)
                pp.shared.target_width, pp.shared.target_height = limit_size_by_one_dimention(pp.shared.target_width, pp.shared.target_height, max_side_length)

    def process(self, pp: scripts_postprocessing.PostprocessedImage, upscale_enabled=True, upscale_mode=1, upscale_by=2.0, max_side_length=0, upscale_to_width=None, upscale_to_height=None, upscale_crop=False, upscaler_1_name=None, upscaler_2_name=None, upscaler_2_visibility=0.0):
        if not upscale_enabled:
            return

        if upscaler_1_name == "None":
            upscaler_1_name = None

        upscaler1 = next(iter([x for x in shared.sd_upscalers if x.name == upscaler_1_name]), None)
        assert upscaler1 or (upscaler_1_name is None), f'could not find upscaler named {upscaler_1_name}'

        if not upscaler1:
            return

        if upscaler_2_name == "None":
            upscaler_2_name = None

        upscaler2 = next(iter([x for x in shared.sd_upscalers if x.name == upscaler_2_name and x.name != "None"]), None)
        assert upscaler2 or (upscaler_2_name is None), f'could not find upscaler named {upscaler_2_name}'

        upscaled_image = self.upscale(pp.image, pp.info, upscaler1, upscale_mode, upscale_by, max_side_length, upscale_to_width, upscale_to_height, upscale_crop)
        pp.info["Postprocess upscaler"] = upscaler1.name

        if upscaler2 and upscaler_2_visibility > 0:
            second_upscale = self.upscale(pp.image, pp.info, upscaler2, upscale_mode, upscale_by, max_side_length, upscale_to_width, upscale_to_height, upscale_crop)
            if upscaled_image.mode != second_upscale.mode:
                second_upscale = second_upscale.convert(upscaled_image.mode)
            upscaled_image = Image.blend(upscaled_image, second_upscale, upscaler_2_visibility)

            pp.info["Postprocess upscaler 2"] = upscaler2.name

        pp.image = upscaled_image

    def image_changed(self):
        with upscale_cache_lock:
            upscale_cache.clear()


class ScriptPostprocessingUpscaleSimple(ScriptPostprocessingUpscale):
    name = "Simple Upscale"
    order = 900
    main_ui_only = True

    def ui(self):
        with FormRow():
            upscaler_name = gr.Dropdown(label='Upscaler', choices=[x.name for x in shared.sd_upscalers], value=shared.sd_upscalers[0].name)
            upscale_by = gr.Slider(minimum=0.05, maximum=8.0, step=0.05, label="Upscale by", value=2)

        return {
            "upscale_by": upscale_by,
            "upscaler_name": upscaler_name,
        }

    def process_firstpass(self, pp: scripts_postprocessing.PostprocessedImage, upscale_by=2.0, upscaler_name=None):
        pp.shared.target_width = int(pp.image.width * upscale_by)
        pp.shared.target_height = int(pp.image.height * upscale_by)

    def process(self, pp: scripts_postprocessing.PostprocessedImage, upscale_by=2.0, upscaler_name=None):
        if upscaler_name is None or upscaler_name == "None":
            return

        upscaler1 = next(iter([x for x in shared.sd_upscalers if x.name == upscaler_name]), None)
        assert upscaler1, f'could not find upscaler named {upscaler_name}'

        pp.image = self.upscale(pp.image, pp.info, upscaler1, 0, upscale_by, 0, 0, 0, False)
        pp.info["Postprocess upscaler"] = upscaler1.name
