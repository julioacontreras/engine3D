# Applies the engine's warning set to a target.
function(engine_set_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 $<$<BOOL:${ENGINE_WARNINGS_AS_ERRORS}>:/WX>)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic
            $<$<BOOL:${ENGINE_WARNINGS_AS_ERRORS}>:-Werror>)
    endif()
endfunction()
