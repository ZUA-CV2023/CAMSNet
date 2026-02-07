import torch
from torch import nn
import torch.nn.functional as F
import model.vgg as vgg_models
from util.util import load_obj
from model.PSPNet import OneModel as PSPNet
import pickle
from model.swin_sccan import SwinTransformer
import os
import numpy as np
import cv2
from model import vit_model

# load word embeddings
def load_obj(name):
    with open(name + ".pkl", "rb") as f:
        embed = torch.from_numpy(pickle.load(f, encoding="latin-1"))
    embed.requires_grad = False
    return embed          # [21, 300]

# The Implementation of General Information Generator
class GIG(nn.Module):
    def __init__(self, in_channels=556, out_channels=256, hidden_size=256):
        super(GIG, self).__init__()

        def block(in_feat, out_feat):
            layers = [nn.Linear(in_feat, out_feat)]
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            layers.append(nn.Dropout(p=0.2))
            return layers

        if hidden_size:
            self.model = nn.Sequential(
                *block(in_channels, hidden_size),
                nn.Linear(hidden_size, out_channels),
                nn.Dropout(0.3)
            )
        else:
            self.model = nn.Sequential(
                nn.Linear(in_channels, out_channels),)
        for m in self.modules():
            if type(m) == nn.Linear:
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0.01)

    def forward(self, embeddings):
        return self.model(embeddings)


# extract the instance support prototype
def Weighted_GAP(supp_feat, mask):
    supp_feat = supp_feat * mask  #2*256*64*64
    feat_h, feat_w = supp_feat.shape[-2:][0], supp_feat.shape[-2:][1]
    area = F.avg_pool2d(mask, (supp_feat.size()[2], supp_feat.size()[3]))  * feat_h* feat_w + 0.0005  #2*1*1*1
    supp_feat = F.avg_pool2d(input=supp_feat, kernel_size=supp_feat.shape[-2:]) * feat_h * feat_w / area #2*256*1*1
    return supp_feat


class MIANet(nn.Module):
    def __init__(self, args, layers=50, classes=2, zoom_factor=8, \
                 criterion=nn.CrossEntropyLoss(ignore_index=255), BatchNorm=nn.BatchNorm2d, \
                 pretrained=True, sync_bn=True, shot=1, ppm_scales=[64, 32, 16, 8], vgg=False,  stride = None):
        super(MIANet,self).__init__()
        assert layers in [50, 101, 152]
        print(ppm_scales)
        assert classes > 1
        self.zoom_factor = zoom_factor
        self.criterion = criterion
        self.shot = args.shot
        self.ppm_scales = ppm_scales
        self.vgg = vgg
        self.stride = stride

        depths = (8,)
        self.num_class = 20
        num_heads = (8,)
        window_size = 8
        mlp_ratio = 1.
        self.window_size = window_size
        pretrain_img_size = 64
        embed_dim = 256
        self.transformer = SwinTransformer(pretrain_img_size=pretrain_img_size, embed_dim=embed_dim,
                                           depths=depths, num_heads=num_heads, window_size=window_size,
                                           mlp_ratio=mlp_ratio, out_indices=tuple(range(len(depths))))
        # initial
        self.pspnet = PSPNet(args)
        backbone_str = 'vgg' if args.vgg else 'resnet' + str(args.layers)

        self.base_vit = vit_model.vit_base_patch16_224(self.num_class)

        # load pre-training PSPNet
        weight_path = 'initmodel/{}/split{}/{}/best.pth'.format(args.data_set, args.split, backbone_str)
        new_param = torch.load(weight_path, map_location=torch.device('cpu'))['state_dict']
        try:
            self.pspnet.load_state_dict(new_param)
            print('INFO: loading PSPNet parameters split: ' + str(args.split))
        except RuntimeError:  # 1GPU loads mGPU model
            for key in list(new_param.keys()):
                new_param[key[7:]] = new_param.pop(key)
            self.pspnet.load_state_dict(new_param)
            print('mGPU transfering-------INFO: loading PSPNet parameters split: ' + str(args.split))

        if self.vgg:
            print('INFO: Using VGG_16 bn')

        else:
            print('INFO: Using ResNet {}'.format(layers))

        # using the pre-trained backbone from PSPNet
        self.layer0, self.layer1, self.layer2, self.layer3, self.layer4 = self.pspnet.layer0, self.pspnet.layer1, self.pspnet.layer2, self.pspnet.layer3, self.pspnet.layer4

        reduce_dim = 256
        if self.vgg:
            fea_dim = 512 + 256
        else:
            fea_dim = 1024 + 512

        self.cls = nn.Sequential(
            nn.Conv2d(reduce_dim, reduce_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(reduce_dim, classes, kernel_size=1)
        )

        self.down_features = nn.Sequential(
            nn.Conv2d(fea_dim, reduce_dim, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.5)
        )

        # for FEM structures--------------------
        self.pyramid_bins = self.ppm_scales
        self.avgpool_list = []
        for bin in self.pyramid_bins:
            self.avgpool_list.append(
                nn.AdaptiveAvgPool2d(bin)
            )

        # mask_add_num = 1
        self.init_merge = []
        self.beta_conv = []
        self.inner_cls = []
        for bin in self.pyramid_bins:
            self.init_merge.append(nn.Sequential(
                nn.Conv2d(reduce_dim * 2  , reduce_dim, kernel_size=1, padding=0, bias=False),
                nn.ReLU(inplace=True),
            ))
            self.beta_conv.append(nn.Sequential(
                nn.Conv2d(reduce_dim, reduce_dim, kernel_size=3, padding=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(reduce_dim, reduce_dim, kernel_size=3, padding=1, bias=False),
                nn.ReLU(inplace=True)
            ))
            self.inner_cls.append(nn.Sequential(
                nn.Conv2d(reduce_dim, reduce_dim, kernel_size=3, padding=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Dropout2d(p=0.1),
                nn.Conv2d(reduce_dim, classes, kernel_size=1)
            ))
        self.init_merge = nn.ModuleList(self.init_merge)
        self.beta_conv = nn.ModuleList(self.beta_conv)
        self.inner_cls = nn.ModuleList(self.inner_cls)

        embed_dim = reduce_dim
        self.init_merge_query = nn.Sequential(
            nn.Conv2d(reduce_dim *2 + 20, embed_dim, kernel_size=1, padding=0, bias=False)
        )
        self.init_merge_supp = nn.Sequential(
            nn.Conv2d(reduce_dim * 2 +1, embed_dim, kernel_size=1, padding=0, bias=False)
        )
        self.init_merge_supp_swim = nn.Sequential(
            nn.Conv2d(2048, embed_dim, kernel_size=1, padding=0, bias=False)
        )

        self.init_merge_query_swim = nn.Sequential(
            nn.Conv2d(2048 + 20, embed_dim, kernel_size=1, padding=0, bias=False)
        )

        self.relu = nn.ReLU(inplace=True)

        self.res1 = nn.Sequential(
            nn.Conv2d(reduce_dim * len(self.pyramid_bins), reduce_dim, kernel_size=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
        )
        self.res2 = nn.Sequential(
            nn.Conv2d(reduce_dim , reduce_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduce_dim, reduce_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )

        self.conv = nn.Conv2d(20,256,kernel_size=3, padding=1, bias=False)

        self.GAP = nn.AdaptiveAvgPool2d(1)

        self.alpha_conv = []
        for idx in range(len(self.pyramid_bins) - 1):
            self.alpha_conv.append(nn.Sequential(
                nn.Conv2d(512, 256, kernel_size=1, stride=1, padding=0, bias=False),
                nn.ReLU()
            ))
        self.alpha_conv = nn.ModuleList(self.alpha_conv)

        # end FEM structures-------------------------
        args.num_classes = 21
        # General Information Generator
        self.GIG = GIG(in_channels=300 + reduce_dim, out_channels=reduce_dim, hidden_size=int(reduce_dim/2))
        self.classifier = nn.Conv2d(in_channels=256, out_channels=args.num_classes - 1, kernel_size=1, bias=False)

         # The implementation of Local Feature Generator
        self.LFG = nn.Sequential(
            nn.Conv2d(in_channels=reduce_dim, out_channels=reduce_dim, kernel_size=3, stride=1, padding=1, bias=False),  # padding=0
            nn.ReLU(),
            nn.Conv2d(in_channels=reduce_dim, out_channels=reduce_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels=reduce_dim, out_channels=reduce_dim, kernel_size=3, stride=1, padding=1, bias=False),
        )

    def generate_prior(self, query_feat_high, final_supp_list, mask_list, fts_size):
        bsize, ch_sz, sp_sz, _ = query_feat_high.size()[:]
        corr_query_mask_list = []
        cosine_eps = 1e-7
        for i, tmp_supp_feat in enumerate(final_supp_list): #2*2048*64*64
            resize_size = tmp_supp_feat.size(2)
            tmp_mask = F.interpolate(mask_list[i], size=(resize_size, resize_size), mode='bilinear', align_corners=True)#2*1*64*64

            tmp_supp_feat = tmp_supp_feat    #1，2048，64，64
            q = query_feat_high.flatten(2).transpose(-2, -1)    #(1,3600,2048)
            s = tmp_supp_feat.flatten(2).transpose(-2, -1)  #(1,4096,2048)

            tmp_query = q
            tmp_query = tmp_query.contiguous().permute(0, 2, 1)  # [bs, c, h*w]    #(1,2048,3600)
            tmp_query_norm = torch.norm(tmp_query, 2, 1, True)   #(1,1,3600)

            tmp_supp = s
            tmp_supp = tmp_supp.contiguous()    #(1,4096,2048)
            tmp_supp_norm = torch.norm(tmp_supp, 2, 2, True)    #(1,4096,1)

            similarity = torch.bmm(tmp_supp, tmp_query) / (torch.bmm(tmp_supp_norm, tmp_query_norm) + cosine_eps)   #1,4096,3600
            similarity = similarity.permute(0, 2, 1)    #1,3600,4096 相似矩阵
            similarity = F.softmax(similarity, dim=-1)      #1,3600,4096
            similarity = torch.bmm(similarity, tmp_mask.flatten(2).transpose(-2, -1)).squeeze(-1) #相似度向量  #1，3600  bmm 是批量矩阵乘法 多了这一行
            similarity = (similarity - similarity.min(1)[0].unsqueeze(1)) / (
                    similarity.max(1)[0].unsqueeze(1) - similarity.min(1)[0].unsqueeze(1) + cosine_eps)  #归一化  1，3600
            corr_query = similarity.view(bsize, 1, sp_sz, sp_sz)    #1，1，60，60
            corr_query = F.interpolate(corr_query, size=fts_size, mode='bilinear', align_corners=True)  #1，1，64，64
            corr_query_mask_list.append(corr_query)
        corr_query_mask = torch.cat(corr_query_mask_list, 1)  #2*1*64*64
        corr_query_mask = (corr_query_mask).mean(1, True) #2*1*64*64
        return corr_query_mask

#s_x=s_input, s_y=s_mask, x=input, y=target, class_chosen=class_chosen

    def forward(self, x, s_x=torch.FloatTensor(1, 1, 3, 473, 473).cuda(), s_y=torch.FloatTensor(1, 1, 473, 473).cuda(),
                y=None, class_chosen=[1, 2, 3, 4] ):
        x_size = x.size()
        bs = x_size[0]

        assert (x_size[2] - 1) % 8 == 0 and (x_size[3] - 1) % 8 == 0
        h = int((x_size[2] - 1) / 8 * self.zoom_factor + 1)
        w = int((x_size[3] - 1) / 8 * self.zoom_factor + 1)
        size = (64, 64)

        #   Query Feature
        with torch.no_grad():
            query_feat_0 = self.layer0(x)
            query_feat_1 = self.layer1(query_feat_0)
            query_feat_2 = self.layer2(query_feat_1)
            query_feat_3 = self.layer3(query_feat_2)
            query_feat_4 = self.layer4(query_feat_3)
            if self.vgg:
                query_feat_2 = F.interpolate(query_feat_2, size=(query_feat_3.size(2), query_feat_3.size(3)),
                                             mode='bilinear', align_corners=True)

        query_feat = torch.cat([query_feat_3, query_feat_2], 1)
        query_feat = self.down_features(query_feat)

        vit_query_feat = self.base_vit(query_feat)
        # cam_query_feat = F.conv2d(vit_query_feat, self.classifier.weight).detach()
        # cam_query_feat_tmp = F.relu(cam_query_feat)
        # cam_query_feat = self.conv(vit_query_feat)
        # cam_query_feat = F.interpolate(cam_query_feat, size=size, mode='bilinear', align_corners=True)


        mask_list = []
        supp_pro_list = []
        supp_feat_list_mid = []
        final_supp_list = []
        for i in range(self.shot):
            mask = (s_y[:, i, :, :] == 1).float().unsqueeze(1)
            mask = F.interpolate(mask, size=(query_feat_3.size(2), query_feat_3.size(3)),mode='bilinear', align_corners=True)
            mask_list.append(mask)
            with torch.no_grad():
                supp_feat_0 = self.layer0(s_x[:, i, :, :, :])
                supp_feat_1 = self.layer1(supp_feat_0)
                supp_feat_2 = self.layer2(supp_feat_1)
                supp_feat_3 = self.layer3(supp_feat_2)
                supp_feat_4 = self.layer4(supp_feat_3)
                final_supp_list.append(supp_feat_4)
                if self.vgg:
                    supp_feat_2 = F.interpolate(supp_feat_2, size=(query_feat_3.size(2), query_feat_3.size(3)),
                                                mode='bilinear', align_corners=True)

            supp_feat = torch.cat([supp_feat_3, supp_feat_2],1)
            supp_feat_mid = self.down_features(supp_feat)
            supp_feat_list_mid.append(supp_feat_mid)
            supp_feat_pro = Weighted_GAP(supp_feat_mid, mask)
            supp_pro_list.append(supp_feat_pro)



        if self.shot > 1:
            supp_feat_mid = supp_feat_list_mid[0]
            for i in range(1, len(supp_feat_list_mid)):
                supp_feat_mid += supp_feat_list_mid[i]
            supp_feat_mid /= len(supp_feat_list_mid)

            supp_feat_final = final_supp_list[0]
            for i in range(1, len(final_supp_list)):
                supp_feat_final += final_supp_list[i]
            supp_feat_final /= len(final_supp_list)

        # vit_supp_feat= self.base_vit(supp_feat_mid)
        # # cam_supp_feat = F.conv2d(vit_supp_feat, self.classifier.weight).detach()
        # # cam_supp_feat_tmp = F.relu(cam_supp_feat)
        # cam_supp_feat = self.conv(vit_supp_feat)
        # cam_supp_feat = F.interpolate(cam_supp_feat, size=size, mode='bilinear', align_corners=True)


        # supp_mask = torch.cat(mask_list, dim=1).mean(1, True)
        # mask = F.interpolate(supp_mask, size= size, mode='bilinear', align_corners=True)

        # Support features/prototypes/masks
        supp_mask = torch.cat(mask_list, dim=1).mean(1, True)  # 2, 1, 64, 64
        # supp_feat = torch.cat(supp_feat_list_mid, dim=-1).mean(-1)  # bs, 256, 64, 64 中间层
        supp_pro = torch.cat(supp_pro_list, dim=2).mean(2, True)  # bs, 256, 1, 1
        supp_pro = supp_pro.expand_as(query_feat)  # bs, 256, 64, 64

        # Prior Similarity Mask   先验相似性掩码   缩放余弦机制
        # corr_query_mask = self.generate_prior(query_feat_4, final_supp_list, mask_list,
        #                                       size)  # corr_query_mask：（1，1，64，64）

        # ========================================
        # Cross Swin Transformer
        # ========================================
        # Adapt query/support features with support prototype
        cam_query_cat = torch.cat([vit_query_feat, query_feat, supp_pro], dim=1)  # 1, 513, 64, 64
        cam_query_feat = self.init_merge_query(cam_query_cat)  # 1, 256, 64, 64
        cam_supp_cat = torch.cat([supp_feat_mid, supp_pro,supp_mask], dim=1)  # bs, 513, 64, 64    这里开始不一样了
        cam_supp_feat = self.init_merge_supp(cam_supp_cat)  # 1, 256, 64, 64

        # cam_query_feat = torch.cat([vit_query_feat, query_feat], dim=1)
        # cam_supp_feat =torch.cat([instance_prototype, supp_feat_mid], dim=1)
        cam_query_feat = F.interpolate(cam_query_feat, size=size, mode='bilinear', align_corners=True)
        cam_supp_feat = F.interpolate(cam_supp_feat, size=size, mode='bilinear', align_corners=True)
        mask = F.interpolate(supp_mask, size=size, mode='bilinear', align_corners=True)


        # Swin transformer (cross)
        query_feat_list = []
        query_feat_list.extend(self.transformer(cam_query_feat, cam_supp_feat, mask))
        # fused_query_feat = []
        vit_query_list = []
        for idx, qry_feat in enumerate(query_feat_list):
            vit_query_list.append(
                self.relu(
                    F.interpolate(qry_feat, size=(size[0], size[1]), mode='bilinear', align_corners=True)
                )
            )
        # for i, tmp_mask in enumerate(mask_list):
        #     mask = tmp_mask[i]
        #     query_feat_list.extend(self.transformer(query_feat, supp_feat, mask))
        #     # fused_query_feat = []
        #     vit_query_list = []
        #     for idx, qry_feat in enumerate(query_feat_list):
        #         vit_query_list.append(
        #             self.relu(
        #                 F.interpolate(qry_feat, size=(size[0], size[1]), mode='bilinear', align_corners=True)
        #             )
        #         )



        # 复制这个张量三次
        new_tensors = [vit_query_list[0].clone() for _ in range(3)]

        # 将这三个新张量添加到 vit_list 中
        vit_query_list.extend(new_tensors)
        init_list = []
        for idx, tmp_bin in enumerate(self.pyramid_bins):
            vit_query_bin = self.beta_conv[idx](vit_query_list[idx]) + vit_query_list[idx]
            inner_out_bin = self.inner_cls[idx](vit_query_bin)
            inner_out_bin = F.interpolate(inner_out_bin, size=(32, 32),
                                          mode='bilinear', align_corners=True)
            init_list.append(inner_out_bin)

        # embeddings
        embeddings = load_obj( 'embeddings/word2vec_coco').cuda()  # 这一步embeddings(21,300)# embeddings [n, d]  coco: [80, 300]
        embeddings = torch.stack([embeddings] * x_size[0], dim=0)  # 这一步embeddings(1,21,300) 制embeddings张量x_size[0]次，并将这些复制的张量沿着第0维堆叠起来，形成一个新的三维张量# expand for concat
        bq, cq, hq, wq = query_feat.shape
        instance_prototype = supp_feat_pro.view(bq, cq).unsqueeze(1).expand(bq, embeddings.shape[1], cq) # (1,21,256) # instance prototype
        anchors = self.GIG(torch.cat((embeddings, instance_prototype), dim=-1))  # [b, 21, c + 300]  #(1,21,556)--->(1,21,256)

        local_features = self.LFG(supp_feat_mid)  #（1，256，7，7）
        if self.training:
            # calculate triplet_loss
            triple_loss = get_triple_loss(anchors, local_features, supp_mask, class_chosen)
        else:
            triple_loss = torch.Tensor([0.0])

        # get corresponding word vectors
        row = list(range(embeddings.shape[0]))
        general_prototype = anchors[row, class_chosen].unsqueeze(-1).unsqueeze(-1)


        out_list = []
        pyramid_feat_list = []
        # FEM  output  make predictions
        for idx, tmp_bin in enumerate(self.pyramid_bins):
            bin = tmp_bin
            query_feat_bin = vit_query_list[idx]
            corr_mask_bin = self.avgpool_list[idx](vit_query_feat)
            supp_feat_bin = general_prototype.expand(-1, -1, bin, bin)
            query_feat_bin = F.interpolate(query_feat_bin, size=[bin,bin], mode='bilinear', align_corners=True)
            # merge_feat_bin = torch.cat([query_feat_bin, supp_feat_bin, corr_mask_bin], 1)
            merge_feat_bin = torch.cat([query_feat_bin, supp_feat_bin], 1)
            merge_feat_bin = self.init_merge[idx](merge_feat_bin)  # (1,256,60,60)

            if idx >= 1:
                pre_feat_bin = pyramid_feat_list[idx - 1].clone()
                pre_feat_bin = F.interpolate(pre_feat_bin, size=(bin, bin), mode='bilinear', align_corners=True)
                rec_feat_bin = torch.cat([merge_feat_bin, pre_feat_bin], 1)
                merge_feat_bin = self.alpha_conv[idx - 1](rec_feat_bin) + merge_feat_bin

            merge_feat_bin = self.beta_conv[idx](merge_feat_bin) + merge_feat_bin
            inner_out_bin = self.inner_cls[idx](merge_feat_bin)
            merge_feat_bin = F.interpolate(merge_feat_bin, size=(32, 32),
                                           mode='bilinear', align_corners=True)
            pyramid_feat_list.append(merge_feat_bin)
            out_list.append(inner_out_bin)

        query_feat = torch.cat(pyramid_feat_list, 1)
        query_feat = self.res1(query_feat)
        query_feat = self.res2(query_feat) + query_feat
        out = self.cls(query_feat)

        #   Output Part
        if self.zoom_factor != 1:
            out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=True)  #此时out（1，2，473，473）

        if self.training:
            main_loss = self.criterion(out, y.long())
            aux_loss_1 = torch.zeros_like(main_loss).cuda()
            aux_loss_2 = torch.zeros_like(main_loss).cuda()


            for idx_k in range(len(init_list)):
                inner_out = init_list[idx_k]
                inner_out = F.interpolate(inner_out, size=(h, w), mode='bilinear', align_corners=True)
                aux_loss_1 = aux_loss_1 + self.criterion(inner_out, y.long())
            aux_loss_1 = aux_loss_1 / len(out_list)

            for idx_k in range(len(out_list)):
                inner_out = out_list[idx_k]
                inner_out = F.interpolate(inner_out, size=(h, w), mode='bilinear', align_corners=True)
                aux_loss_2 = aux_loss_2 + self.criterion(inner_out, y.long())
            aux_loss_2 = aux_loss_2 / len(out_list)


            return out.max(1)[1], main_loss, aux_loss_1, aux_loss_2, triple_loss # out, l_seg1, l_seg2, triplet loss
        else:
            return out

def get_triple_loss(anchors, local_features, mask, class_chosen):
    """
    Args:
        anchors: prototypes: [b, n_class, c]
        local_features:  [b, c, h, w]
        mask: [b,1,h,w]
        class_chosen: [b, ]  int

    Returns: triplet_loss
    """
    b, c, h, w = local_features.shape
    mask = F.interpolate(mask.float(), size=(h, w), mode="nearest").view(b, -1)
    local_features = local_features.view(b, c, -1).permute(0, 2, 1).contiguous()

    # c = 256
    # b, _, h, w = mask.shape
    # local_features = F.interpolate(local_features.float(), size=(h, w), mode="nearest").view(b, -1)
    # local_features = local_features.view(b, c, -1).permute(0, 2, 1).contiguous()
    # mask = mask.view(b, -1)
    triplet_loss = torch.Tensor([0.0]).cuda()
    length = 1   # number of triplets

    # hard triplet dig
    count = b
    for i in range(b):
        anchor_list = []
        mask_i = mask[i]       # [h*w]
        negative_list_i = local_features[i][mask_i == 0]
        positive_list_i = local_features[i][mask_i > 0]

        anchor_list_i_mu = anchors[i][int(class_chosen[i])].unsqueeze(0)
        for sample_i in range(length):
            anchor_list.append(anchor_list_i_mu)
        anchor_list = torch.cat(anchor_list, dim=0)

        if positive_list_i.shape[0] <length or negative_list_i.shape[0]< length:  # if none postive or negtive is not found due to down-sapmling
            temp_loss = torch.Tensor([0.0]).cuda()
            count = count - 1
        else:
            temp_loss = hard_triplet_dig(anchor_list, positive_list_i, negative_list_i)

        triplet_loss = triplet_loss + temp_loss

    return triplet_loss / max(count, 1)

def hard_triplet_dig(anchor, positive, negative):
    """
    Args:
        anchor: [length, c]
        positive: [nums_x, c]
        negative: [nums_y, c]
    Returns: triplet loss
    """
    for i in range(anchor.shape[0]):
        edu_distance_pos = F.pairwise_distance(F.normalize(anchor[i], p=2, dim=-1),
                                                 F.normalize(positive, p=2, dim=-1))
        edu_distance_neg = F.pairwise_distance(F.normalize(anchor[i], p=2, dim=-1), torch.mean(F.normalize(negative, p=2, dim=-1), dim=0, keepdim=True))
        neg_val, _ = edu_distance_neg.sort()
        pos_val, _ = edu_distance_pos.sort()

        triplet_loss = max(0, 0.5 + pos_val[-1] - neg_val[0])   # 0.5
    return triplet_loss