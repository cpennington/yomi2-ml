/*
 * YomiBot.dylib: the macOS counterpart of ../loader.c (see docs/netbot.md). yomibot.sh starts the game with this
 * library in DYLD_INSERT_LIBRARIES, which the game's own signature allows; no game file is changed. In the process
 * "Yomi 2" only, a thread waits for the game's Mono runtime to load Assembly-CSharp, then loads the embedded payload
 * (YomiBot.dll) from memory and calls Yomi.DropIn.Entry.Init(). Any failure goes to YomiBot.log and leaves the game
 * untouched.
 */
#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

extern char yomi_payload[], yomi_payload_end[];

static char dir[PATH_MAX], log_path[PATH_MAX + 32];

static void logf_(const char *fmt, ...)
{
    FILE *f = log_path[0] ? fopen(log_path, "a") : NULL;
    if (!f) return;
    time_t now = time(NULL); struct tm t; localtime_r(&now, &t);
    fprintf(f, "%02d:%02d:%02d [loader] ", t.tm_hour, t.tm_min, t.tm_sec);
    va_list ap; va_start(ap, fmt); vfprintf(f, fmt, ap); va_end(ap);
    fputc('\n', f);
    fclose(f);
}

/* The loaded library that holds the Mono runtime (the game: libmonobdwgc-2.0.dylib). */
static void *find_mono(void)
{
    for (uint32_t i = 0; i < _dyld_image_count(); i++)
    {
        const char *path = _dyld_get_image_name(i), *base = path ? strrchr(path, '/') : NULL;
        if (!base || strncmp(base + 1, "libmono", 7) != 0) continue;
        void *h = dlopen(path, RTLD_LAZY | RTLD_NOLOAD);
        if (h && dlsym(h, "mono_get_root_domain")) return h;
        if (h) dlclose(h);
    }
    return NULL;
}

#define GET(ret, name, ...) ret (*name)(__VA_ARGS__) = (ret (*)(__VA_ARGS__))dlsym(mono, #name); \
    if (!name) { logf_("mono has no %s", #name); return NULL; }

static void *worker(void *unused)
{
    (void)unused;
    void *mono = NULL;
    for (int i = 0; i < 6000 && !(mono = find_mono()); i++) usleep(100000);
    if (!mono) { logf_("the Mono runtime never loaded; not starting"); return NULL; }
    GET(void *, mono_get_root_domain, void)
    GET(void *, mono_thread_attach, void *)
    GET(void, mono_thread_detach, void *)
    GET(void *, mono_assembly_name_new, const char *)
    GET(void *, mono_assembly_loaded, void *)
    GET(void *, mono_image_open_from_data_with_name, char *, unsigned int, int, int *, int, const char *)
    GET(void *, mono_assembly_load_from_full, void *, const char *, int *, int)
    GET(void *, mono_assembly_get_image, void *)
    GET(void *, mono_class_from_name, void *, const char *, const char *)
    GET(void *, mono_class_get_method_from_name, void *, const char *, int)
    GET(void *, mono_runtime_invoke, void *, void *, void **, void **)
    GET(void *, mono_object_to_string, void *, void **)
    GET(char *, mono_string_to_utf8, void *)

    logf_("Mono runtime found; waiting for its root domain");
    void *domain = NULL;
    for (int i = 0; i < 6000 && !(domain = mono_get_root_domain()); i++) usleep(100000);
    if (!domain) { logf_("no Mono root domain; not starting"); return NULL; }
    sleep(1);   /* let the domain finish setting up before attaching */
    void *thread = mono_thread_attach(domain);
    logf_("attached to Mono; waiting for Assembly-CSharp");
    void *aname = mono_assembly_name_new("Assembly-CSharp");
    for (int i = 0; i < 3000 && !mono_assembly_loaded(aname); i++) usleep(200000);
    if (!mono_assembly_loaded(aname)) { logf_("Assembly-CSharp never loaded; not starting"); goto done; }
    usleep(500000);   /* let the game finish loading its own assemblies */

    char fname[PATH_MAX + 32];
    snprintf(fname, sizeof fname, "%s/YomiBot.dll", dir);   /* a name only: nothing is read from this path */
    int status = 0;
    unsigned int len = (unsigned int)(yomi_payload_end - yomi_payload);
    void *image = mono_image_open_from_data_with_name(yomi_payload, len, 1, &status, 0, fname);
    if (!image) { logf_("payload image did not open (status %d)", status); goto done; }
    void *assembly = mono_assembly_load_from_full(image, fname, &status, 0);
    if (!assembly) { logf_("payload assembly did not load (status %d)", status); goto done; }
    void *klass = mono_class_from_name(mono_assembly_get_image(assembly), "Yomi.DropIn", "Entry");
    void *method = klass ? mono_class_get_method_from_name(klass, "Init", 0) : NULL;
    if (!method) { logf_("Yomi.DropIn.Entry.Init not found"); goto done; }
    logf_("payload loaded (%u bytes); starting", len);
    void *exc = NULL;
    mono_runtime_invoke(method, NULL, NULL, &exc);
    if (exc)
    {
        void *exc2 = NULL, *s = mono_object_to_string(exc, &exc2);
        logf_("Entry.Init threw: %s", s && !exc2 ? mono_string_to_utf8(s) : "(no message)");
    }
done:
    mono_thread_detach(thread);
    return NULL;
}

__attribute__((constructor)) static void start(void)
{
    char exe[PATH_MAX]; uint32_t n = sizeof exe;
    if (_NSGetExecutablePath(exe, &n) != 0) return;
    const char *base = strrchr(exe, '/');
    if (strcmp(base ? base + 1 : exe, "Yomi 2") != 0) return;   /* not a helper process */
    unsetenv("DYLD_INSERT_LIBRARIES");   /* nor anything the game starts */

    const char *d = getenv("YOMIBOT_DIR");
    if (!d || !*d || strlen(d) >= sizeof dir) return;
    strcpy(dir, d);
    snprintf(log_path, sizeof log_path, "%s/YomiBot.log", dir);
    FILE *f = fopen(log_path, "w");   /* a fresh log each launch */
    if (f) fclose(f);
    logf_("YomiBot.dylib loaded in Yomi 2");
    pthread_t t;
    if (pthread_create(&t, NULL, worker, NULL) == 0) pthread_detach(t);
}
