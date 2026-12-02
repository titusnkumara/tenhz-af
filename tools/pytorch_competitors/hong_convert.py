import os
import sys, torch, builtins, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resnet1d_hong')); import net1d
import torch.nn.modules as M, torch._utils as U
allow = [builtins.set, collections.OrderedDict, net1d.BasicBlock, net1d.BasicStage, net1d.MyConv1dPadSame, net1d.MyMaxPool1dPadSame, net1d.Net1D, net1d.Swish,
         torch.FloatStorage, torch.LongStorage, U._rebuild_parameter, U._rebuild_tensor_v2, M.batchnorm.BatchNorm1d, M.container.ModuleList,
         M.conv.Conv1d, M.dropout.Dropout, M.linear.Linear, M.pooling.MaxPool1d]
with torch.serialization.safe_globals(allow):
    m = torch.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resnet1d_hong', 'model_released.pth'), map_location='cpu', weights_only=True)
print(type(m).__name__, sum(p.numel() for p in m.parameters()))
print({k: getattr(m, k) for k in ['in_channels','base_filters','ratio','filter_list','m_blocks_list','kernel_size','stride','groups_width','n_classes','use_bn','use_do'] if hasattr(m, k)})
torch.save(m.state_dict(), os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resnet1d_hong', 'model_released_state_dict.pt'))
