import sys
import subprocess 
# numpy compatibility stuff - had issues with this on different machines
try:
    import numpy
    import numpy as np
    import numpy._core
except ImportError:
    if 'numpy' in sys.modules and hasattr(sys.modules['numpy'], 'core'):
        if not hasattr(sys.modules['numpy'], '_core'):
            sys.modules['numpy._core'] = sys.modules['numpy'].core
        if hasattr(sys.modules['numpy'].core, 'multiarray') and not hasattr(sys.modules['numpy'].core, '_multiarray_umath'):
             pass 

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import os
import random
import glob
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import warnings

warnings.filterwarnings("ignore", message=".*weights_only.*")

# Channel attention from CBAM paper
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)

# Spatial attention 
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(concat))

# CBAM module - combines channel + spatial
class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


# Main model - ResNet50 with CBAM blocks added
class ResNet50_CBAM(nn.Module):
    def __init__(self, num_classes=4, reduction=16):
        super(ResNet50_CBAM, self).__init__()
        resnet = models.resnet50(weights=None) 

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        # adding CBAM after each layer
        self.cbam1 = CBAM(256, reduction)
        self.cbam2 = CBAM(512, reduction)
        self.cbam3 = CBAM(1024, reduction)
        self.cbam4 = CBAM(2048, reduction)

        self.avgpool = resnet.avgpool
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(2048, num_classes),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.cbam1(x)

        x = self.layer2(x)
        x = self.cbam2(x)

        x = self.layer3(x)
        x = self.cbam3(x)

        x = self.layer4(x)
        x = self.cbam4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def enable_dropout_inference(self):
        # keeps dropout on during inference for MC dropout
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()


# wrapper class for running predictions
class InferenceWrapper:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.attention_maps = {}
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        # register hooks to capture attention maps
        def get_activation(name):
            def hook(model, input, output):
                self.attention_maps[name] = output.detach()
            return hook

        self.hooks.append(self.model.cbam2.spatial_attention.register_forward_hook(get_activation('cbam2')))
        self.hooks.append(self.model.cbam3.spatial_attention.register_forward_hook(get_activation('cbam3')))
        self.hooks.append(self.model.cbam4.spatial_attention.register_forward_hook(get_activation('cbam4')))

    def predict(self, image_tensor, num_samples=10):
        self.attention_maps = {} 
        self.model.eval()
        self.model.enable_dropout_inference()
        
        image_tensor = image_tensor.to(self.device)
        probabilities = []
        
        with torch.no_grad():
            for _ in range(num_samples):
                outputs = self.model(image_tensor)
                probs = F.softmax(outputs, dim=1)
                probabilities.append(probs.cpu().numpy())
                
        probability_stack = np.stack(probabilities)
        mean_probs = np.mean(probability_stack, axis=0)[0]
        
        epsilon = 1e-10 
        entropy = -np.sum(mean_probs * np.log(mean_probs + epsilon))
        
        return mean_probs, entropy, self.attention_maps


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

# load the trained model
def load_model_safely(device):
    potential_files = ['best_cbam_model_v2.pth', 'best_cbam_model.pth']
    model_path = None
    
    for f in potential_files:
        if os.path.exists(f):
            model_path = f
            break
            
    if model_path is None:
        print(f"Error: No model file found (checked {potential_files}).")
        sys.exit(1)

    print(f"Loading model from {model_path}...")

    try:
        model = ResNet50_CBAM(num_classes=4)
        
        # fix for newer pytorch versions
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(model_path, map_location=device)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            class_names = checkpoint.get('class_names', ['glioma', 'meningioma', 'notumor', 'pituitary'])
        else:
            state_dict = checkpoint
            class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

        model.load_state_dict(state_dict)
        model.to(device)
        
        wrapper = InferenceWrapper(model, device)
        return wrapper, class_names
    except Exception as e:
        print(f"\nCRITICAL ERROR LOADING WEIGHTS: {e}")
        print("Try ensuring your PyTorch version matches the environment where the model was trained.")
        sys.exit(1)


def preprocess_image(image_path_or_obj):
    # standard imagenet preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    try:
        if isinstance(image_path_or_obj, str):
            image = Image.open(image_path_or_obj).convert('RGB')
        else:
            image = image_path_or_obj.convert('RGB')
            
        return transform(image).unsqueeze(0)
    except Exception as e:
        print(f"Preprocessing error: {e}")
        return None


# visualization function - creates attention map overlay
def visualize_results(image_input, pred_class, confidence, entropy_score, current_maps, true_label="Unknown"):
    if not current_maps:
        return

    plt.switch_backend('Agg')  # prevents freezing
    
    # get original image
    if isinstance(image_input, str):
        original_img = Image.open(image_input).convert('RGB')
    else:
        original_img = image_input.convert('RGB')
    original_img = original_img.resize((224, 224))
    
    # fuse the attention maps from different layers
    fused_map = np.zeros((224, 224))
    weights = {'cbam2': 0.4, 'cbam3': 0.4, 'cbam4': 0.2}  # layer weights
    
    for name, raw_tensor in current_maps.items():
        att = raw_tensor.cpu().squeeze().numpy()
        
        v_min, v_max = np.min(att), np.max(att)
        range_span = v_max - v_min
        
        if range_span > 1e-5:
            att = (att - v_min) / range_span
        else:
            att = np.zeros_like(att)
        
        # clip noise
        att[att < 0.2] = 0 
        
        att_pil = Image.fromarray((att * 255).astype(np.uint8))
        att_pil = att_pil.resize((224, 224), resample=Image.BICUBIC)
        att_upscaled = np.array(att_pil) / 255.0
        
        w = weights.get(name, 0.33)
        fused_map += att_upscaled * w

    f_min, f_max = np.min(fused_map), np.max(fused_map)
    if (f_max - f_min) > 1e-5:
        fused_map = (fused_map - f_min) / (f_max - f_min)
    
    # figure out where the model is looking
    max_idx = np.unravel_index(np.argmax(fused_map), fused_map.shape)
    r_pct, c_pct = max_idx[0] / 224, max_idx[1] / 224
    v_str = "Upper" if r_pct < 0.33 else "Center" if r_pct < 0.66 else "Lower"
    h_str = "Left" if c_pct < 0.33 else "Center" if c_pct < 0.66 else "Right"
    location_desc = f"{v_str} {h_str}"

    # create heatmap overlay
    heatmap = cm.viridis(fused_map)[:, :, :3]
    opacity_factor = max(0.3, confidence) 
    
    original_np = np.array(original_img) / 255.0
    overlay = (original_np * (1 - opacity_factor*0.6)) + (heatmap * (opacity_factor*0.6))
    
    # calculate reliability metrics
    max_entropy = np.log(4) 
    entropy_ratio = entropy_score / max_entropy
    confusion_pct = min(100, (entropy_ratio ** 2) * 100)
    reliability_score = 100 - confusion_pct

    if reliability_score > 75:
        status_icon = "[+] RELIABLE"
        interp_msg = "Model is focused."
    elif reliability_score > 50:
        status_icon = "[!] UNCERTAIN"
        interp_msg = "Moderate uncertainty."
    else:
        status_icon = "[x] UNSTABLE"
        interp_msg = "High entropy (Guessing)."

    match_msg = ""
    if true_label != "Unknown":
        if true_label.lower() == pred_class.lower():
            match_msg = "MATCH (Correct)"
        else:
            match_msg = f"MISMATCH (True: {true_label.upper()})"

    # text report for display
    text_report = (
        f"AI DIAGNOSTIC REPORT\n"
        f"====================\n"
        f"Status: {status_icon}\n\n"
        f"CLINICAL FINDINGS\n"
        f"-----------------\n"
        f"• Pred:  {pred_class.upper()}\n"
        f"• Conf:  {confidence:.1%} (Raw Probability)\n"
        f"• Match: {match_msg}\n\n"
        f"RELIABILITY ANALYSIS\n"
        f"--------------------\n"
        f"• Reliability: {reliability_score:.1f}%\n"
        f"• Ambiguity:   {confusion_pct:.1f}%\n"
        f"• Interpretation: {interp_msg}\n\n"
        f"VISUALIZATION NOTE\n"
        f"------------------\n"
        f"Map brightness scales with\n"
        f"confidence. Faded map =\n"
        f"Low certainty."
    )

    # make the plot
    plt.figure(figsize=(16, 6))
    
    plt.subplot(1, 3, 1)
    plt.imshow(original_img)
    plt.title(f"True Label: {true_label.upper()}")
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(overlay)
    plt.title(f"Attention Focus\n(Opacity = Confidence)")
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.axis('off')
    plt.text(0.05, 0.5, text_report, fontsize=11, va='center', fontfamily='monospace',
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray', boxstyle='round,pad=1'))
    
    plt.tight_layout()
    
    output_filename = "latest_result.png"
    plt.savefig(output_filename, dpi=100)
    plt.close('all') 

    # open result with system viewer
    print(f"\n[INFO] Opening result in system viewer: {output_filename}")
    if sys.platform == 'darwin':       
        subprocess.call(('open', output_filename))
    elif sys.platform == 'win32':      
        os.startfile(output_filename)
    else:                              
        subprocess.call(('xdg-open', output_filename))


def get_random_sample_image(base_dir='./sample_images'):
    # picks random image from sample folder
    if not os.path.exists(base_dir):
        print(f"\nError: Directory '{base_dir}' not found.")
        return None, None

    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff', '*.JPG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(base_dir, '**', ext), recursive=True))

    if not image_files:
        print(f"\nError: No valid image files found in '{base_dir}'.")
        return None, None

    selected_path = random.choice(image_files)
    try:
        true_label = os.path.basename(os.path.dirname(selected_path))
    except:
        true_label = "Unknown"
        
    return selected_path, true_label


def run_demo():
    print("="*50)
    print("Brain Tumor Classification Demo (Freeze-Proof)")
    print("Trustworthy AI: Multi-Scale CBAM + Entropy Uncertainty")
    print("="*50)
    
    device = get_device()
    print(f"Using device: {device}")

    inference_engine, class_names = load_model_safely(device)

    while True:
        print("\n" + "="*30)
        print("MAIN MENU")
        print("1. Enter path to an MRI image file manually")
        print("2. Pick a random image from local './sample_images' folder")
        print("q. Quit")
        
        choice = input("\nEnter choice: ").strip()

        if choice.lower() == 'q':
            print("Exiting...")
            break
        
        image_input_obj = None
        current_true_label = "Unknown"
        
        if choice == '1':
            path = input("Please enter full path to image: ").strip().strip("'").strip('"')
            if os.path.exists(path):
                try:
                    image_input_obj = Image.open(path).convert('RGB')
                    print(f"Loaded: {path}")
                except Exception as e:
                    print(f"Error opening image file: {e}")
                    continue
            else:
                print("File not found.")
                continue

        elif choice == '2':
            image_path, label = get_random_sample_image()
            if image_path is None: continue
            
            current_true_label = label
            try:
                image_input_obj = Image.open(image_path).convert('RGB')
                print(f"Selected: {image_path}")
            except Exception as e:
                print(f"Error loading image: {e}")
                continue
        else:
            print("Invalid choice.")
            continue

        try:
            input_tensor = preprocess_image(image_input_obj)
            if input_tensor is None: continue

            print("\nRunning Inference (MC Dropout)...")
            mean_probs, uncertainty_score, attention_maps = inference_engine.predict(input_tensor)
            
            pred_idx = np.argmax(mean_probs)
            pred_class = class_names[pred_idx]
            confidence = mean_probs[pred_idx]

            print("-" * 30)
            print(f"TRUE LABEL: {current_true_label.upper()}")
            print(f"PREDICTION: {pred_class.upper()}")
            print(f"Confidence: {confidence*100:.2f}%")
            print(f"Entropy:    {uncertainty_score:.4f}")
            print("-" * 30)
            
            visualize_results(image_input_obj, pred_class, confidence, uncertainty_score, attention_maps, current_true_label)
            
        except Exception as e:
            print(f"Prediction Error: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    run_demo()