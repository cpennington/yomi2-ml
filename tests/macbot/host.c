/*
 * Stand-in for the Mac game: hosts a Mono runtime, loads the stand-in Assembly-CSharp and waits for YomiBot.log to say
 * the patches went in, then asks the game's own code whether they work. Exit code 0 if they do.
 * Environment: TEST_MONO (the runtime dylib), TEST_MONO_LIB, TEST_MONO_ETC, TEST_CSHARP.
 */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define GET(ret, name, ...) ret (*name)(__VA_ARGS__) = (ret (*)(__VA_ARGS__))dlsym(mono, #name); \
    if (!name) { fprintf(stderr, "mono has no %s\n", #name); return 3; }

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (getenv("DYLD_INSERT_LIBRARIES")) printf("DYLD_INSERT_LIBRARIES is still set\n");
    void *mono = dlopen(getenv("TEST_MONO"), RTLD_LAZY | RTLD_LOCAL);
    if (!mono) { fprintf(stderr, "%s\n", dlerror()); return 3; }
    GET(void, mono_config_parse, const char *)
    GET(void, mono_set_dirs, const char *, const char *)
    GET(void *, mono_jit_init_version, const char *, const char *)
    GET(void *, mono_domain_assembly_open, void *, const char *)
    GET(void *, mono_assembly_get_image, void *)
    GET(void *, mono_class_from_name, void *, const char *, const char *)
    GET(void *, mono_class_get_method_from_name, void *, const char *, int)
    GET(void *, mono_runtime_invoke, void *, void *, void **, void **)
    GET(void *, mono_object_unbox, void *)
    mono_set_dirs(getenv("TEST_MONO_LIB"), getenv("TEST_MONO_ETC"));
    mono_config_parse(NULL);   /* the library names file access needs */
    void *domain = mono_jit_init_version("Yomi 2", "v4.0.30319");
    void *game = mono_domain_assembly_open(domain, getenv("TEST_CSHARP"));
    if (!game) { fprintf(stderr, "stand-in game did not load\n"); return 3; }
    void *check = mono_class_get_method_from_name(mono_class_from_name(mono_assembly_get_image(game), "", "YRulesGame"), "Check", 0);
    void *exc = NULL;
    printf("check before the patches: %d\n", *(int *)mono_object_unbox(mono_runtime_invoke(check, NULL, NULL, &exc)));

    const char *d = getenv("YOMIBOT_DIR");
    char log[4096], line[4096];
    snprintf(log, sizeof log, "%s/YomiBot.log", d ? d : ".");
    int patched = 0;
    for (int i = 0; i < 240 && !patched; i++)
    {
        usleep(250000);
        FILE *f = fopen(log, "r");
        while (f && fgets(line, sizeof line, f)) if (strstr(line, "patched;")) patched = 1;
        if (f) fclose(f);
    }
    int works = *(int *)mono_object_unbox(mono_runtime_invoke(check, NULL, NULL, &exc));
    printf("patched in the log: %d; check after the patches: %d\n", patched, works);
    fflush(stdout);
    _exit(patched && works ? 0 : 1);
}
