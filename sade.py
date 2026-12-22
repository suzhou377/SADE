import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

def sade_loss(model,
              semantic_explor,
              logit_explor,
              fusion_explor,
              x_nat,
              y,
              contrastive,
              step_size=2 / 255,
              epsilon=8 / 255,
              perturb_steps=10,
              theta1=1,
              theta2=1,
              theta3=1,
              theta4=0.1,
              k=10,
              epoch=75,
              sade_epoch=75):
    model.eval()
    criterion_kl = nn.KLDivLoss(reduction='batchmean')
    x_adv = x_nat.detach() + torch.FloatTensor(*x_nat.shape).uniform_(-epsilon, epsilon).cuda()
    for index in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            loss_pgd = F.cross_entropy(model(x_adv)[0], y)
        grad = torch.autograd.grad(loss_pgd, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x_nat - epsilon), x_nat + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
    model.train()
    x_adv = Variable(torch.clamp(x_adv, 0.0, 1.0), requires_grad=False)
    nat_logit, nat_emb = model(x_nat)
    adv_logit, adv_emb = model(x_adv)
    if epoch >= sade_epoch:
        explor_up_nat, explor_down_nat = semantic_explor(nat_emb)
        explor_up_adv, explor_down_adv = semantic_explor(adv_emb)
        semantic_loss = (contrastive(explor_down_nat, explor_down_adv, labels=y) + contrastive(explor_up_nat, explor_up_adv, labels=y) + contrastive(nat_emb, adv_emb, labels=y)) / 3
        explor_fuse_nat, explor_fuse_adv = (explor_up_nat + explor_down_nat) / 2, (explor_up_adv + explor_down_adv) / 2
        explor_nat_logit, mu_nat, logvar_nat = logit_explor(explor_fuse_nat, n_samples=k)
        explor_adv_logit, mu_adv, logvar_adv = logit_explor(explor_fuse_adv, n_samples=k)
        dis_loss = (logit_explor.kl_loss(mu_nat, logvar_nat) + logit_explor.kl_loss(mu_adv, logvar_adv)) / 2
        nat_fusion, adv_fusion = fusion_explor(nat_logit, explor_nat_logit), fusion_explor(adv_logit, explor_adv_logit)
        anchor_nat_logit, anchor_adv_logit = torch.mean(explor_nat_logit, dim=1), torch.mean(explor_adv_logit, dim=1)
        logit_loss = (F.mse_loss(nat_logit, nat_fusion) + F.mse_loss(adv_logit, adv_fusion) +
                      F.mse_loss(anchor_nat_logit, nat_fusion) + F.mse_loss(anchor_adv_logit, adv_fusion)) / 4
        ce_loss = F.cross_entropy(adv_logit, y)
        align_loss = criterion_kl(F.log_softmax(adv_logit, dim=1), F.softmax(nat_logit, dim=1))
        loss = ce_loss + theta1 * align_loss + theta2 * semantic_loss + theta3 * logit_loss + theta4 * dis_loss

        return loss
    else:
        loss = F.cross_entropy(adv_logit, y)
    return loss