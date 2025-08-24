import torch
from PIL import Image
import numpy as np
from data import DataPreprocessor
from model import FasterViT, TextFeatureExtractor, CrossModalModel
import torch.nn.functional as F
import os
import argparse
from torchvision import transforms

# 图像预处理管道（必须与训练时一致）
test_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def load_model(model_path, device):
    """加载预训练模型"""
    # 初始化模型组件
    faster_vit = FasterViT(
        dim=96, in_dim=64, depths=[2, 2, 6, 2],
        window_size=[8, 8, 8, 8], ct_size=1, mlp_ratio=4,
        num_heads=[3, 6, 12, 24], resolution=224, num_classes=0
    )
    txt_encoder = TextFeatureExtractor(
        input_dim=768, hidden_dim=512, num_tencoder=4,
        num_heads=8, max_seq_len=64, dropout=0.1
    )
    model = CrossModalModel(faster_vit, txt_encoder, 512, 512)
    
    # 加载权重
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model.to(device)

def preprocess_image(image_path, transform):
    """单张图像预处理"""
    img = Image.open(image_path).convert('RGB')
    return transform(img).unsqueeze(0)  # 增加batch维度

def load_text_embeddings():
    """加载并处理预计算的文本嵌入"""
    preprocessor = DataPreprocessor(
        image_dir="/home/rzzn/xh/flickr30k_images",
        caption_file="/home/rzzn/xh/captions.txt"
    )
    _, _, test_df = preprocessor.get_datasets()
    
    # 保持三维结构 [n_samples, seq_len, hidden_dim]
    text_embeddings = [emb.astype(np.float32) for emb in test_df['embedding']]
    captions = test_df['caption'].tolist()
    
    return text_embeddings, captions

def compute_text_features(model, text_embeddings, device):
    """批量计算文本特征"""
    text_features = []
    with torch.no_grad():
        for emb in text_embeddings:
            # 使用有效的虚拟图像输入
            dummy_img = torch.zeros(1, 3, 256, 256).to(device)
            txt_tensor = torch.tensor(emb).unsqueeze(0).to(device)  # [1, seq_len, dim]
            
            # 获取文本特征
            _, txt_feat = model(dummy_img, txt_tensor)
            txt_feat = txt_feat.mean(dim=1).squeeze()  # 全局平均并去除batch维度
            text_features.append(txt_feat.cpu().numpy())
    return text_features

def find_top_matches(image_feat, text_features, captions, top_k=5):
    """计算相似度并返回top结果"""
    similarities = []
    image_feat = image_feat.squeeze().cpu().numpy()  # 确保一维 [512]
    
    for txt_feat, caption in zip(text_features, captions):
        # 转换并验证维度
        img_tensor = torch.tensor(image_feat, dtype=torch.float32)
        txt_tensor = torch.tensor(txt_feat, dtype=torch.float32)
        
        # 关键修复：确保输入为向量形式
        if len(img_tensor.shape) == 1:
            img_tensor = img_tensor.unsqueeze(0)  # [1, 512]
        if len(txt_tensor.shape) == 1:
            txt_tensor = txt_tensor.unsqueeze(0)  # [1, 512]
        
        # 计算余弦相似度
        sim = F.cosine_similarity(img_tensor, txt_tensor, dim=1).item()
        similarities.append((sim, caption))
    
    return sorted(similarities, key=lambda x: x[0], reverse=True)[:top_k]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', type=str, default='/home/rzzn/xh/test_img/65567.jpg',
                       help='Path to input image')
    parser.add_argument('--model_path', type=str, default='best_model.pth',
                       help='Path to trained model')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. 加载模型
    model = load_model(args.model_path, device)
    
    # 2. 预处理图像
    image_tensor = preprocess_image(args.image_path, test_transform).to(device)
    
    # 3. 加载文本嵌入
    text_embeddings, captions = load_text_embeddings()
    
    # 4. 提取图像特征
    with torch.no_grad():
        # 使用有效文本输入（取第一个样本）
        dummy_txt = torch.tensor(text_embeddings[0]).unsqueeze(0).to(device)
        img_feats, _ = model(image_tensor, dummy_txt)
        img_feats = img_feats.mean(dim=1).squeeze()  # 全局平均并去除batch维度
    
    # 5. 批量计算文本特征
    text_features = compute_text_features(model, text_embeddings, device)
    
    # 6. 计算并获取top结果
    top_matches = find_top_matches(img_feats, text_features, captions)
    
    # 7. 输出结果
    print(f"\nTop matches for {os.path.basename(args.image_path)}:")
    for i, (score, caption) in enumerate(top_matches, 1):
        print(f"[Top {i}] Similarity: {score:.4f}\nCaption: {caption}\n")

if __name__ == "__main__":
    main()