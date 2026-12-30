#pragma once

#include "cuda/kernels/hopper/strassen_winograd/hopper_f16_sw_interleaved_presum_cooperative_max_fusion.cuh"

namespace hopper_f16_full_fusion {

using Cluster = Shape<_1,_2,_1>;
constexpr int Stages = 3;
using Presums = AllPresums<PresumGlobalKernel, PresumGlobalKernel, PresumGlobalKernel, PresumGlobalKernel,
                           PresumGlobalKernel, PresumGlobalKernel, PresumGlobalKernel, PresumGlobalKernel>;
using Groups = StrassenLevel1Groups<
    StrassenPresum<1, 0, TileShape, Presums>,
    StrassenLevel1MiGroup<1, 0, TileShape, Cluster, Stages,
        RWMTypes<>,
        RWCTypes<CUW<1, LayoutNone, LayoutInterim, Expr<Plus<0>>>,
                 CUW<0, LayoutFinal, LayoutNone, Expr<Plus<1>>>,
                 CUW<1, LayoutFinal, LayoutNone, Expr<Plus<2>>, Expr<Plus<1, MemShared, LayoutInterim>>>,
                 CUW<3, LayoutNone, LayoutInterim, Expr<Plus<3>>>,
                 CUW<2, LayoutFinal, LayoutNone, Expr<Neg<6>>>,
                 CUW<3, LayoutFinal, LayoutNone, Expr<Plus<4>>, Expr<Plus<3, MemShared, LayoutInterim>>>,
                 CUW<1, LayoutFinal, LayoutNone, Expr<Plus<5>>, Expr<Plus<1, MemGlobal, LayoutFinal>>>>,
        Presums, 0, 0, 1, 2, 3, 6, 4, 5>>;
using Schedule = ScheduleStrassenGroups<
    ParallelMiGroups<KernelSchedule, EpilogueSchedule, false, FusedMiGroup<7, 0>>>;

template <typename LayoutB_>
using Kernels = cutlass::gemm::device::StrassenGemmKernels<
    Groups, Schedule, ProblemShape, ArchTag, OperatorClass,
    ElementA, LayoutA, cutlass::layout::OriginalLayout,
    ElementB, LayoutB_, cutlass::layout::OriginalLayout,
    ElementC, LayoutC, cutlass::layout::OriginalLayout,
    ElementAccumulator, Cluster, cute::Int<Stages>,
    Shape<_2,_256>, cute::conditional_t<cute::is_same_v<LayoutB_, cutlass::layout::ColumnMajor>, Shape<_4,_128>, Shape<_2,_256>>,
    cutlass::gemm::device::PresumOpt<>,
    AlignmentA, AlignmentB, AlignmentC, ElementD>;

template <typename LayoutB_>
using Gemm = HopperF16InterleavedPresumCooperativeMaxFusionBase<StrassenGemmUniversalAdapter<Kernels<LayoutB_>>>;

}

using HopperF16SwKernelPresumCooperativeFullFusionTmaReduce_2x256_2x256_OptNo_1x2_TTT =
    hopper_f16_full_fusion::Gemm<cutlass::layout::RowMajor>;
using HopperF16SwKernelPresumCooperativeFullFusionTmaReduce_2x256_4x128_OptNo_1x2_TNT =
    hopper_f16_full_fusion::Gemm<cutlass::layout::ColumnMajor>;