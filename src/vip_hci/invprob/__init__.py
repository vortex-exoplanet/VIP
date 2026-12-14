"""
Subpackage ``invprob`` aims to contain post-processing algorithms based on an
inverse problem approach, such as ANDROMEDA [MUG09]_ / [CAN15]_, Forward Model
Matched Filter [RUF17]_ / [DAH21a]_, PACO [FLA18]_ or PACO ASDI [FLA20]_.
"""

from .andromeda import *
from .fmmf import *
from .paco import *
from .paco_asdi import *
