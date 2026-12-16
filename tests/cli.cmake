cmake_minimum_required(VERSION 3.16)

set(data "${CMAKE_CURRENT_LIST_DIR}/data")
set(source "${data}/source.txt")
set(target "${data}/target.txt")
set(matches "${data}/matches.txt")

function(run_cli expected_status match_file)
    execute_process(
        COMMAND "${PROGRAM}" "${source}" "${target}" "${match_file}" ${ARGN}
        OUTPUT_VARIABLE output ERROR_VARIABLE errors RESULT_VARIABLE status
        OUTPUT_STRIP_TRAILING_WHITESPACE TIMEOUT 30)
    if(NOT "${status}" STREQUAL "${expected_status}")
        message(FATAL_ERROR "Expected exit ${expected_status}, got ${status}: ${errors}")
    endif()
    if(NOT status EQUAL 0)
        if(NOT output STREQUAL "")
            message(FATAL_ERROR "Failed registration must not print a matrix")
        endif()
        return()
    endif()

    # Every successful invocation must recover the documented source-to-target pose.
    string(REGEX REPLACE "[ \r\n\t]+" ";" values "${output}")
    list(LENGTH values count)
    if(NOT count EQUAL 16)
        message(FATAL_ERROR "Expected a 4 x 4 matrix, got: ${output}")
    endif()
    # CMake math only supports integers, so specify a tolerance interval for each value.
    set(zero -1e-7 1e-7)
    set(one 0.9999999 1.0000001)
    set(minus_one -1.0000001 -0.9999999)
    set(ty -0.5000001 -0.4999999)
    set(tz 0.1999999 0.2000001)
    set(expected zero minus_one zero one  one zero zero ty  zero zero one tz  zero zero zero one)
    foreach(i RANGE 0 15)
        list(GET values ${i} actual)
        list(GET expected ${i} interval)
        list(GET ${interval} 0 low)
        list(GET ${interval} 1 high)
        if(NOT actual MATCHES "^-?[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$" OR
           actual LESS low OR actual GREATER high)
            message(FATAL_ERROR "Unexpected matrix entry ${i}: ${actual}")
        endif()
    endforeach()
endfunction()

run_cli(0 "${matches}" --indices)
run_cli(0 "${data}/pairs.txt" --threads 2)
run_cli(1 "${matches}" --indices --threads 0)

set(short "${CMAKE_CURRENT_BINARY_DIR}/insufficient_matches.txt")
file(WRITE "${short}" "1 1\n2 2\n")
run_cli(2 "${short}" --indices)
set(invalid "${CMAKE_CURRENT_BINARY_DIR}/invalid_matches.txt")
file(WRITE "${invalid}" "0 0\n1 1\n2 -1\n")
run_cli(1 "${invalid}" --indices)
