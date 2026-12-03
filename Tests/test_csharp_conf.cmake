# Exercise native configuration, task selection, arguments and errors through CLI.
set(test_dir "${CMAKE_CURRENT_BINARY_DIR}/csharp conf smoke")
file(MAKE_DIRECTORY "${test_dir}")
set(script "${test_dir}/check.csx")
file(WRITE "${script}" [=[
if ((long)CONF.marker != 42 || !((string)CONF_PATH).EndsWith("/config.json") ||
    !((string)CONF_DIR).EndsWith("/csharp conf smoke") || (string)arg[1] != "é漢字 | spaces")
    throw new Exception("C# configuration or argument injection failed");
if (!object.ReferenceEquals(Model, Mimir.Model) || !object.ReferenceEquals(model, Model))
    throw new Exception("aliases");
Console.WriteLine("CSHARP_CONF_OK");
]=])
string(REPLACE "\\" "/" script "${script}")
set(block "{\"scripts\":[{\"script\":\"${script}\",\"args\":[\"é漢字 | spaces\"]}]}")
foreach(mode root nested task)
    set(options)
    if(mode STREQUAL root)
        set(config "{\"marker\":42,\"csharp\":${block}}")
    elseif(mode STREQUAL nested)
        set(config "{\"marker\":42,\"run\":{\"csharp\":${block}}}")
    else()
        set(config "{\"marker\":42,\"tasks\":{\"check\":{\"csharp\":${block}}}}")
        set(options --run check)
    endif()
    file(WRITE "${test_dir}/config.json" "${config}")
    execute_process(COMMAND "${MIMIR_BIN}" --conf "${test_dir}/config.json" ${options}
        RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT status EQUAL 0 OR NOT output MATCHES "CSHARP_CONF_OK")
        message(FATAL_ERROR "C# ${mode} config failed: ${status}\n${output}\n${error}")
    endif()
endforeach()
file(WRITE "${test_dir}/args.csx" [=[
if ((string)arg[1] != "--literal" || (string)arg[2] != "é漢字 | spaces" || arg.Count != 3)
    throw new Exception("CLI argument separator lost");
]=])
execute_process(COMMAND "${MIMIR_BIN}" --csharp "${test_dir}/args.csx" -- --literal "é漢字 | spaces"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "C# argument separator failed: ${status}\n${output}\n${error}")
endif()
file(WRITE "${script}" "throw new Exception(\"intentional failure\");\n")
execute_process(COMMAND "${MIMIR_BIN}" --csharp "${script}"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(status EQUAL 0)
    message(FATAL_ERROR "Uncaught C# error returned success")
endif()
file(REMOVE_RECURSE "${test_dir}")
