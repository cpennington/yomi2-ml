/*
 * Test host for the drop-in winhttp.dll, outside the game: hosts the game's own Mono runtime (mono-2.0-bdwgc.dll from
 * the install) with the game's Managed folder, loads Assembly-CSharp like the game does, then loads winhttp.dll from
 * this exe's folder, whose loader thread should load the payload and patch the game types. Build it as Yomi2.exe in
 * a scratch folder (the loader only starts in an exe of that name); python/build_dropin.py --test does it all.
 *
 *   Yomi2.exe <game folder> [seconds to wait, default 30]
 * Exit code 0 if YomiBot.log says the patches went in.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef void (*mono_set_dirs_t)(const char *assembly_dir, const char *config_dir);
typedef void (*mono_set_assemblies_path_t)(const char *path);
typedef void *(*mono_jit_init_version_t)(const char *name, const char *version);
typedef void *(*mono_domain_assembly_open_t)(void *domain, const char *name);

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) { fprintf(stderr, "usage: Yomi2.exe <game folder> [seconds]\n"); return 2; }
    int secs = argc > 2 ? atoi(argv[2]) : 30;
    char managed[MAX_PATH], etc[MAX_PATH], monodll[MAX_PATH], csharp[MAX_PATH];
    snprintf(managed, MAX_PATH, "%s\\Yomi2_Data\\Managed", argv[1]);
    snprintf(etc, MAX_PATH, "%s\\MonoBleedingEdge\\etc", argv[1]);
    snprintf(monodll, MAX_PATH, "%s\\MonoBleedingEdge\\EmbedRuntime\\mono-2.0-bdwgc.dll", argv[1]);
    snprintf(csharp, MAX_PATH, "%s\\Assembly-CSharp.dll", managed);

    HMODULE mono = LoadLibraryA(monodll);
    if (!mono) { fprintf(stderr, "cannot load %s (%lu)\n", monodll, GetLastError()); return 3; }
    mono_set_dirs_t set_dirs = (mono_set_dirs_t)GetProcAddress(mono, "mono_set_dirs");
    mono_set_assemblies_path_t set_path = (mono_set_assemblies_path_t)GetProcAddress(mono, "mono_set_assemblies_path");
    mono_jit_init_version_t jit_init = (mono_jit_init_version_t)GetProcAddress(mono, "mono_jit_init_version");
    mono_domain_assembly_open_t open = (mono_domain_assembly_open_t)GetProcAddress(mono, "mono_domain_assembly_open");
    if (!set_dirs || !jit_init || !open) { fprintf(stderr, "mono exports missing\n"); return 3; }
    printf("mono loaded; set_dirs\n");
    set_dirs(managed, etc);
    if (set_path) set_path(managed);

    /* The drop-in, as UnityPlayer.dll would load it (by name, from the exe's folder first). */
    HMODULE drop = LoadLibraryA("winhttp.dll");
    char dropPath[MAX_PATH] = "";
    if (drop) GetModuleFileNameA(drop, dropPath, MAX_PATH);
    printf("winhttp.dll: %s\n", drop ? dropPath : "NOT LOADED");
    FARPROC open_fn = drop ? GetProcAddress(drop, "WinHttpOpen") : NULL;
    printf("WinHttpOpen forwarded: %s\n", open_fn ? "yes" : "no");

    void *domain = jit_init("Yomi2", "v4.0.30319");
    printf("mono domain: %p\n", domain);
    void *asm_ = open(domain, csharp);
    printf("Assembly-CSharp: %p\n", asm_);

    char log[MAX_PATH], line[4096];
    GetModuleFileNameA(NULL, log, MAX_PATH);
    strcpy(strrchr(log, '\\') + 1, "YomiBot.log");
    int ok = 0;
    for (int i = 0; i < secs * 4 && !ok; i++)
    {
        Sleep(250);
        FILE *f = fopen(log, "r");
        if (!f) continue;
        while (fgets(line, sizeof line, f)) if (strstr(line, "patched;")) ok = 1;
        fclose(f);
    }
    FILE *f = fopen(log, "r");
    if (f) { while (fgets(line, sizeof line, f)) fputs(line, stdout); fclose(f); }
    printf(ok ? "PASS: payload loaded and patched\n" : "FAIL: no 'patched' line in YomiBot.log\n");
    fflush(stdout);
    ExitProcess(ok ? 0 : 1);   /* skip Mono shutdown */
}
