if(FLAGTREE_TLE)
    set(_TLE_IR_LIBS TleIR) # flagtree tle raw
else()
    set(_TLE_IR_LIBS "")
endif()

add_triton_library(TritonToTritonGPU
    RelayoutTritonGPU.cpp
    TritonGPUConversion.cpp
    TritonToTritonGPUPass.cpp

    DEPENDS
    TritonConversionPassIncGen
    TritonGPUTableGen
    TritonGPUAttrDefsIncGen
    TritonGPUCTAAttrIncGen
    TritonGPUTypeInterfacesIncGen
    TritonGPUOpInterfacesIncGen

    LINK_LIBS PUBLIC
    MLIRIR
    MLIRPass
    MLIRTransforms
    TritonIR
    ProtonIR
    TritonGPUIR
    ${_TLE_IR_LIBS}
)

if(FLAGTREE_COMMON_IR_ENABLED)
    target_link_libraries(TritonToTritonGPU PUBLIC WarpIRIR)
    target_link_libraries(TritonToTritonGPU PRIVATE TritonAnalysis)
endif()
