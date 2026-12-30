#pragma once

#include "cuda/kernels/hopper/strassen_winograd/hopper_fp8_blockwise_scaling_sw_kernel_presum_cooperative_max_fusion.cuh"

namespace hopper_fp8_full_fusion {

using Tile = Shape<_256,_128,_128>;
using Cluster = Shape<_1,_1,_1>;
constexpr int Stages = 3;
using PresumTile = Shape<_16,_128>;
using Groups = StrassenLevel1Groups<
    StrassenPresum<1, 0, Tile, AllPresumsM0>,
    StrassenLevel1MiGroup<1, 0, Tile, Cluster, Stages,
        RWMTypes<>,
        RWCTypes<CUW<1, LayoutNone, LayoutInterim, Expr<Plus<0>>>,
                 CUW<0, LayoutFinal, LayoutNone, Expr<Plus<1>>>,
                 CUW<1, LayoutFinal, LayoutNone, Expr<Plus<2>>, Expr<Plus<1, MemShared, LayoutInterim>>>,
                 CUW<3, LayoutNone, LayoutInterim, Expr<Plus<3>>>,
                 CUW<2, LayoutFinal, LayoutNone, Expr<Neg<6>>>,
                 CUW<3, LayoutFinal, LayoutNone, Expr<Plus<4>>, Expr<Plus<3, MemShared, LayoutInterim>>>,
                 CUW<1, LayoutFinal, LayoutNone, Expr<Plus<5>>, Expr<Plus<1, MemGlobal, LayoutFinal>>>>,
        AllPresumsM0, 0, 0, 1, 2, 3, 6, 4, 5>>;
using Schedule = ScheduleStrassenGroups<
    ParallelMiGroups<KernelSchedule, EpilogueSchedule, false, FusedMiGroup<7, 0>>>;

template <typename LayoutCD_>
using Kernels = cutlass::gemm::device::StrassenGemmKernels<
    Groups, Schedule, ProblemShape, ArchTag, OperatorClass,
    ElementA, cute::tuple<LayoutA, LayoutSFA>, SubMatLayoutA,
    ElementB, cute::tuple<LayoutB, LayoutSFB>, SubMatLayoutB,
    ElementC, LayoutCD_, cutlass::layout::OriginalLayout,
    ElementAccumulator, Cluster, cute::Int<Stages>,
    PresumTile, PresumTile, cutlass::gemm::device::PresumOpt<>,
    AlignmentA, AlignmentB, AlignmentC, ElementD>;

}

template <typename LayoutCD_>
using HopperFp8GlobalPresumCooperative256FullFusionTmaReduce =
    cutlass::gemm::device::StrassenGemmUniversalAdapter<hopper_fp8_full_fusion::Kernels<LayoutCD_>>;