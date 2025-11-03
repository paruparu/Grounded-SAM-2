import os
import cv2
import json
import torch
import numpy as np
import supervision as sv

from pathlib import Path
from tqdm import tqdm
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor, build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor 
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from utils.track_utils import sample_points_from_masks
from utils.video_utils import create_video_from_images

"""
Video Tracking with Full Data Export
This script performs object tracking on video and exports:
- Mask data (.npy files)
- Metadata (JSON files with object IDs, bounding boxes, class names)
- Visualization images (.jpg files)
- Final video (.mp4 file)
"""

"""
Hyperparam for Ground and Tracking
"""
MODEL_ID = "IDEA-Research/grounding-dino-tiny"
VIDEO_PATH = "./assets/video-cut.mp4"
TEXT_PROMPT = "handle."
OUTPUT_VIDEO_PATH = "./output_video-cut.mp4"
SOURCE_VIDEO_FRAME_DIR = "./custom_video_frames"
SAVE_TRACKING_RESULTS_DIR = "./tracking_results"
MASK_DATA_DIR = "./mask_data"
JSON_DATA_DIR = "./json_data"
PROMPT_TYPE_FOR_VIDEO = "box" # choose from ["point", "box", "mask"]

"""
Step 1: Environment settings and model initialization for SAM 2
"""
# use bfloat16 for the entire notebook
torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

if torch.cuda.get_device_properties(0).major >= 8:
    # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# init sam image predictor and video predictor model
sam2_checkpoint = "./checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

video_predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint)
sam2_image_model = build_sam2(model_cfg, sam2_checkpoint)
image_predictor = SAM2ImagePredictor(sam2_image_model)

# build grounding dino from huggingface
model_id = MODEL_ID
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained(model_id)
grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)


"""
Custom video input directly using video files
"""
video_info = sv.VideoInfo.from_video_path(VIDEO_PATH)  # get video info
print(video_info)
frame_generator = sv.get_video_frames_generator(VIDEO_PATH, stride=1, start=0, end=None)

# saving video to frames
source_frames = Path(SOURCE_VIDEO_FRAME_DIR)
source_frames.mkdir(parents=True, exist_ok=True)

with sv.ImageSink(
    target_dir_path=source_frames, 
    overwrite=True, 
    image_name_pattern="{:05d}.jpg"
) as sink:
    for frame in tqdm(frame_generator, desc="Saving Video Frames"):
        sink.save_image(frame)

# scan all the JPEG frame names in this directory
frame_names = [
    p for p in os.listdir(SOURCE_VIDEO_FRAME_DIR)
    if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG"]
]
frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))

# init video predictor state
inference_state = video_predictor.init_state(video_path=SOURCE_VIDEO_FRAME_DIR)

ann_frame_idx = 0  # the frame index we interact with
"""
Step 2: Prompt Grounding DINO for box coordinates
"""

# prompt grounding dino to get the box coordinates on specific frame
img_path = os.path.join(SOURCE_VIDEO_FRAME_DIR, frame_names[ann_frame_idx])
image = Image.open(img_path)
inputs = processor(images=image, text=TEXT_PROMPT, return_tensors="pt").to(device)
with torch.no_grad():
    outputs = grounding_model(**inputs)

results = processor.post_process_grounded_object_detection(
    outputs,
    inputs.input_ids,
    threshold=0.4,
    text_threshold=0.3,
    target_sizes=[image.size[::-1]]
)

input_boxes = results[0]["boxes"].cpu().numpy()
confidences = results[0]["scores"].cpu().numpy().tolist()
class_names = results[0]["labels"]

print("Detected boxes:", input_boxes)
print("Detected objects:", class_names)

# Check if any objects were detected
if len(input_boxes) == 0 or len(class_names) == 0:
    raise ValueError(
        f"No objects detected with text prompt '{TEXT_PROMPT}'. "
        f"Please try:\n"
        f"1. Adjusting TEXT_PROMPT to match objects in the video\n"
        f"2. Lowering the threshold (currently threshold=0.4, text_threshold=0.3)\n"
        f"3. Using a different frame index (currently ann_frame_idx={ann_frame_idx})"
    )

# prompt SAM image predictor to get the mask for the object
image_predictor.set_image(np.array(image.convert("RGB")))

# process the detection results
OBJECTS = class_names

# prompt SAM 2 image predictor to get the mask for the object
masks, scores, logits = image_predictor.predict(
    point_coords=None,
    point_labels=None,
    box=input_boxes,
    multimask_output=False,
)
# convert the mask shape to (n, H, W)
if masks.ndim == 4:
    masks = masks.squeeze(1)

"""
Step 3: Register each object's positive points to video predictor with seperate add_new_points call
"""

assert PROMPT_TYPE_FOR_VIDEO in ["point", "box", "mask"], "SAM 2 video predictor only support point/box/mask prompt"

# If you are using point prompts, we uniformly sample positive points based on the mask
if PROMPT_TYPE_FOR_VIDEO == "point":
    # sample the positive points from mask for each objects
    all_sample_points = sample_points_from_masks(masks=masks, num_points=10)

    for object_id, (label, points) in enumerate(zip(OBJECTS, all_sample_points), start=1):
        labels = np.ones((points.shape[0]), dtype=np.int32)
        _, out_obj_ids, out_mask_logits = video_predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=ann_frame_idx,
            obj_id=object_id,
            points=points,
            labels=labels,
        )
# Using box prompt
elif PROMPT_TYPE_FOR_VIDEO == "box":
    for object_id, (label, box) in enumerate(zip(OBJECTS, input_boxes), start=1):
        _, out_obj_ids, out_mask_logits = video_predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=ann_frame_idx,
            obj_id=object_id,
            box=box,
        )
# Using mask prompt is a more straightforward way
elif PROMPT_TYPE_FOR_VIDEO == "mask":
    for object_id, (label, mask) in enumerate(zip(OBJECTS, masks), start=1):
        labels = np.ones((1), dtype=np.int32)
        _, out_obj_ids, out_mask_logits = video_predictor.add_new_mask(
            inference_state=inference_state,
            frame_idx=ann_frame_idx,
            obj_id=object_id,
            mask=mask
        )
else:
    raise NotImplementedError("SAM 2 video predictor only support point/box/mask prompts")


"""
Step 4: Propagate the video predictor to get the segmentation results for each frame
"""
video_segments = {}  # video_segments contains the per-frame segmentation results
for out_frame_idx, out_obj_ids, out_mask_logits in video_predictor.propagate_in_video(inference_state):
    video_segments[out_frame_idx] = {
        out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
        for i, out_obj_id in enumerate(out_obj_ids)
    }

"""
Step 5: Visualize the segment results across the video and save them
Also export mask data and metadata
"""

# Create output directories
if not os.path.exists(SAVE_TRACKING_RESULTS_DIR):
    os.makedirs(SAVE_TRACKING_RESULTS_DIR)
if not os.path.exists(MASK_DATA_DIR):
    os.makedirs(MASK_DATA_DIR)
if not os.path.exists(JSON_DATA_DIR):
    os.makedirs(JSON_DATA_DIR)

ID_TO_OBJECTS = {i: obj for i, obj in enumerate(OBJECTS, start=1)}

print(f"\nProcessing {len(video_segments)} frames...")
for frame_idx, segments in tqdm(video_segments.items(), desc="Saving frame data"):
    img = cv2.imread(os.path.join(SOURCE_VIDEO_FRAME_DIR, frame_names[frame_idx]))
    
    object_ids = list(segments.keys())
    masks = list(segments.values())
    masks = np.concatenate(masks, axis=0)
    
    # Get image dimensions for mask
    img_height, img_width = img.shape[:2]
    
    # Save mask data as numpy array (each pixel value = object_id)
    mask_img = np.zeros((img_height, img_width), dtype=np.uint16)
    for i, (obj_id, mask) in enumerate(zip(object_ids, masks)):
        # Resize mask if needed to match image dimensions
        if mask.shape != (img_height, img_width):
            mask_resized = cv2.resize(mask.astype(np.uint8), (img_width, img_height), interpolation=cv2.INTER_NEAREST).astype(bool)
        else:
            mask_resized = mask
        mask_img[mask_resized] = obj_id
    
    # Save mask data
    mask_path = os.path.join(MASK_DATA_DIR, f"mask_{frame_idx:05d}.npy")
    np.save(mask_path, mask_img)
    
    # Save metadata as JSON
    frame_data = {
        "frame_idx": int(frame_idx),
        "frame_name": frame_names[frame_idx],
        "image_height": int(img_height),
        "image_width": int(img_width),
        "num_objects": len(object_ids),
        "objects": []
    }
    
    for obj_id, mask in zip(object_ids, masks):
        # Resize mask if needed for bounding box calculation
        if mask.shape != (img_height, img_width):
            mask_resized = cv2.resize(mask.astype(np.uint8), (img_width, img_height), interpolation=cv2.INTER_NEAREST).astype(bool)
        else:
            mask_resized = mask
        
        # Calculate bounding box from mask
        coords = np.argwhere(mask_resized)
        if len(coords) > 0:
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)
            
            obj_data = {
                "object_id": int(obj_id),
                "class_name": ID_TO_OBJECTS[obj_id],
                "bbox": [int(x_min), int(y_min), int(x_max), int(y_max)],  # [x1, y1, x2, y2]
                "bbox_area": int((x_max - x_min) * (y_max - y_min)),
                "mask_area": int(mask_resized.sum()),  # Number of pixels in mask
                "mask_shape": list(mask_resized.shape)
            }
            frame_data["objects"].append(obj_data)
    
    # Save JSON metadata
    json_path = os.path.join(JSON_DATA_DIR, f"frame_{frame_idx:05d}.json")
    with open(json_path, "w") as f:
        json.dump(frame_data, f, indent=2)
    
    # Visualize
    detections = sv.Detections(
        xyxy=sv.mask_to_xyxy(masks),  # (n, 4)
        mask=masks, # (n, h, w)
        class_id=np.array(object_ids, dtype=np.int32),
    )
    box_annotator = sv.BoxAnnotator()
    annotated_frame = box_annotator.annotate(scene=img.copy(), detections=detections)
    label_annotator = sv.LabelAnnotator()
    annotated_frame = label_annotator.annotate(annotated_frame, detections=detections, labels=[ID_TO_OBJECTS[i] for i in object_ids])
    mask_annotator = sv.MaskAnnotator()
    annotated_frame = mask_annotator.annotate(scene=annotated_frame, detections=detections)
    cv2.imwrite(os.path.join(SAVE_TRACKING_RESULTS_DIR, f"annotated_frame_{frame_idx:05d}.jpg"), annotated_frame)


"""
Step 6: Convert the annotated frames to video
"""
print(f"\nCreating final video: {OUTPUT_VIDEO_PATH}")
create_video_from_images(SAVE_TRACKING_RESULTS_DIR, OUTPUT_VIDEO_PATH)

print(f"\n=== Output Summary ===")
print(f"Mask data: {MASK_DATA_DIR}/")
print(f"JSON metadata: {JSON_DATA_DIR}/")
print(f"Visualization images: {SAVE_TRACKING_RESULTS_DIR}/")
print(f"Final video: {OUTPUT_VIDEO_PATH}")
print(f"Total frames processed: {len(video_segments)}")

