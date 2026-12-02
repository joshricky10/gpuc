/*
 * gc.c – Graphics-C-Compiler (gC)
 *
 * C-artige shading-Sprache als Alternative zu GLSL mit Unterstützung fuer:
 *   - elementare GPU-Typen: bool/int/uint/float, Vektoren (b/i/u/vec2..4),
 *     Matrizen (mat2/3/4), Sampler2D
 *   - structs, Arrays (feste Laenge), String-Konstanten (Constant-Pool,
 *     kein GPU-Arithmetik-Typ wie in echten Shadern, aber wie gewuenscht
 *     unterstuetzt: Konstanten, Debug-Notes, Gleichheitsvergleich)
 * Pipeline: Lexer -> Parser/AST -> Typcheck + Codegen (virtuelle Register)
 *           -> Text-Listing (.gcir) + Binaerformat (.gcb)
 *
 * Aufruf:
 *   gc [--check] [-o datei.gcb] quelle.gc
 *   gc                     -> eingebautes Demoshader-Listing auf der Konsole
 *
 * Keine libm noetig; reine Standard-C-Abhaengigkeit (libc).
 */

#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

/* X11-Host (maximiert/resizbar) ist standardmaessig aktiv; mit
 * -DNO_X11 abschaltbar. Keine libm, keine FreeType-Abhaengigkeit:
 * die Mini-TTF-Rasterung laeuft eigen und schreibt direkt in den
 * Framebuffer (GPU-Puffer). */
#ifndef NO_X11
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/Xatom.h>
#include <EGL/egl.h>
#include <GL/gl.h>
#endif

#define MAX_ID    64
#define MAX_TOK   64
#define MAX_REG   1024
#define MAX_INS   4096
#define MAX_POOL  2048
#define MAX_ERR   256

#define MAX_ASSETS 256
#define ASSET_NAME_LEN 64

typedef struct {
    char name[ASSET_NAME_LEN];
    char path[1024];
    unsigned char *data;
    size_t size;
} Asset;

static Asset assets[MAX_ASSETS];
static int nassets = 0;

/* ============================== Typystem ============================== */

enum {
    TY_VOID = 0,
    TY_BOOL, TY_INT, TY_UINT, TY_FLOAT,
    TY_BVEC2, TY_BVEC3, TY_BVEC4,
    TY_IVEC2, TY_IVEC3, TY_IVEC4,
    TY_UVEC2, TY_UVEC3, TY_UVEC4,
    TY_VEC2,  TY_VEC3,  TY_VEC4,
    TY_MAT2, TY_MAT3, TY_MAT4,
    TY_ARRAY, TY_STRUCT, TY_STRING, TY_SAMPLER2D
};

typedef struct Type Type;
struct Type {
    int kind;
    int count;        /* Vektor-Lanes / Array-Laenge */
    Type *base;       /* Array-Elementtyp */
    int sid;          /* Struktur-Index */
};

static Type types[1024];
static int ntypes = 0;

static Type *mk_type(int kind, int count, Type *base, int sid)
{
    Type *t = &types[ntypes++];
    t->kind = kind;
    t->count = count;
    t->base = base;
    t->sid = sid;
    return t;
}

static Type *scalar_cache[5] = { NULL, NULL, NULL, NULL, NULL };

static Type *ty_bool(void)  { if (!scalar_cache[0]) scalar_cache[0] = mk_type(TY_BOOL,1,NULL,-1); return scalar_cache[0]; }
static Type *ty_int(void)   { if (!scalar_cache[1]) scalar_cache[1] = mk_type(TY_INT, 1,NULL,-1); return scalar_cache[1]; }
static Type *ty_uint(void)  { if (!scalar_cache[2]) scalar_cache[2] = mk_type(TY_UINT,1,NULL,-1); return scalar_cache[2]; }
static Type *ty_float(void) { if (!scalar_cache[3]) scalar_cache[3] = mk_type(TY_FLOAT,1,NULL,-1); return scalar_cache[3]; }
static Type *ty_void(void)  { if (!scalar_cache[4]) scalar_cache[4] = mk_type(TY_VOID,0,NULL,-1); return scalar_cache[4]; }

static Type *ty_vector(int kind, int n)
{
    return mk_type(kind, n, NULL, -1);
}
static Type *ty_array(Type *base, int n)
{
    return mk_type(TY_ARRAY, n, base, -1);
}
static Type *ty_struct(int sid)
{
    return mk_type(TY_STRUCT, 1, NULL, sid);
}
static Type *ty_string(void) { static Type *t=NULL; if(!t) t=mk_type(TY_STRING,1,NULL,-1); return t; }
static Type *ty_sampler(void){ static Type *t=NULL; if(!t) t=mk_type(TY_SAMPLER2D,1,NULL,-1); return t; }

static int ty_is_scalar(int k)  { return k >= TY_BOOL && k <= TY_FLOAT; }
static int ty_is_vector(int k)  { return k >= TY_BVEC2 && k <= TY_VEC4; }
static int ty_is_mat(int k)     { return k >= TY_MAT2 && k <= TY_MAT4; }

static int vec_lanes(int k)
{
    if (k == TY_BVEC2 || k == TY_IVEC2 || k == TY_UVEC2 || k == TY_VEC2) return 2;
    if (k == TY_BVEC3 || k == TY_IVEC3 || k == TY_UVEC3 || k == TY_VEC3) return 3;
    if (k == TY_BVEC4 || k == TY_IVEC4 || k == TY_UVEC4 || k == TY_VEC4) return 4;
    return 0;
}

static int type_equal(const Type *a, const Type *b)
{
    if (!a || !b) return false;
    if (a->kind != b->kind) return false;
    if (ty_is_vector(a->kind) || ty_is_mat(a->kind)) return true;
    if (a->kind == TY_ARRAY) return a->count == b->count && type_equal(a->base, b->base);
    if (a->kind == TY_STRUCT) return a->sid == b->sid;
    if (ty_is_scalar(a->kind)) return true;
    return false;
}
static int type_size(const Type *t)
{
    if (!t) return 0;
    if (ty_is_scalar(t->kind) || t->kind == TY_STRING || t->kind == TY_SAMPLER2D) return 4;
    if (ty_is_vector(t->kind)) return 4 * vec_lanes(t->kind);
    if (t->kind == TY_MAT2) return 4 * 2 * 2;
    if (t->kind == TY_MAT3) return 4 * 3 * 3;
    if (t->kind == TY_MAT4) return 4 * 4 * 4;
    if (t->kind == TY_ARRAY) return type_size(t->base) * t->count;
    return 4;
}

static const char *type_name(const Type *t)
{
    static char bufs[4][64];
    static int tb = 0;
    char *buf = bufs[tb];
    tb = (tb + 1) & 3;
    if (!t) return "?";
    switch (t->kind) {
    case TY_VOID: return "void";
    case TY_BOOL: return "bool";
    case TY_INT:  return "int";
    case TY_UINT: return "uint";
    case TY_FLOAT:return "float";
    case TY_BVEC2:return "bvec2"; case TY_BVEC3:return "bvec3"; case TY_BVEC4:return "bvec4";
    case TY_IVEC2:return "ivec2"; case TY_IVEC3:return "ivec3"; case TY_IVEC4:return "ivec4";
    case TY_UVEC2:return "uvec2"; case TY_UVEC3:return "uvec3"; case TY_UVEC4:return "uvec4";
    case TY_VEC2: return "vec2";  case TY_VEC3: return "vec3";  case TY_VEC4: return "vec4";
    case TY_MAT2: return "mat2"; case TY_MAT3: return "mat3"; case TY_MAT4: return "mat4";
    case TY_STRING: return "string";
    case TY_SAMPLER2D: return "sampler2D";
    case TY_ARRAY: snprintf(buf,64,"array<%s,%d>",type_name(t->base),t->count); return buf;
    case TY_STRUCT: snprintf(buf,64,"struct#%d",t->sid); return buf;
    }
    return "?";
}

/* ============================== Strukturen ============================== */

typedef struct {
    char name[MAX_ID];
    int nmem;
    char mname[16][MAX_ID];
    Type *mtype[16];
    int moff[16];
} StructDef;

static StructDef structs[64];
static int nstructs = 0;

/* ============================== Konstanten-Pool ============================== */

enum { CP_F = 0, CP_I = 1, CP_S = 2 };

typedef struct {
    int tag;
    float fval;
    int ival;
    char sval[128];
} Const;

static Const pool[MAX_POOL];
static int npool = 0;

static int pool_add_float(float v)
{
    int idx = npool++;
    pool[idx].tag = CP_F;
    pool[idx].fval = v;
    return idx;
}
static int pool_add_int(int v)
{
    int idx = npool++;
    pool[idx].tag = CP_I;
    pool[idx].ival = v;
    return idx;
}
static int pool_add_string(const char *s)
{
    int idx = npool++;
    pool[idx].tag = CP_S;
    snprintf(pool[idx].sval, sizeof(pool[idx].sval), "%s", s);
    return idx;
}

/* ============================== Lexer ============================== */

enum {
    T_EOF = 0, T_ID, T_INT, T_FLOAT, T_STR,
    T_LP, T_RP, T_LB, T_RB, T_LC, T_RC,
    T_COMMA, T_SEMI, T_COLON, T_DOT, T_QUEST,
    T_ASSIGN, T_EQ, T_NE, T_LT, T_LE, T_GT, T_GE,
    T_PLUS, T_MINUS, T_STAR, T_SLASH, T_PERCENT,
    T_AND, T_OR, T_BANG, T_AMP, T_PIPE, T_CARET, T_TILDE,
    T_PLUSEQ, T_MINEQ, T_STAREQ, T_SLASHEQ
};

typedef struct {
    int kind;
    char text[MAX_TOK];
    int ival;
    double fval;
    int line, col;
} Token;

typedef struct {
    const char *src;
    size_t pos;
    int line, col;
    Token cur;
} Lex;

static void lex_init(Lex *l, const char *src)
{
    l->src = src;
    l->pos = 0;
    l->line = 1;
    l->col = 1;
    memset(&l->cur, 0, sizeof(l->cur));
}

static int l_peek(Lex *l) { return l->src[l->pos]; }

static Token lex_next(Lex *l)
{
    while (l_peek(l) != '\0') {
        char c = l_peek(l);
        if (c == ' ' || c == '\t' || c == '\r') { l->pos++; l->col++; continue; }
        if (c == '\n') { l->pos++; l->line++; l->col = 1; continue; }
        if (c == ';' && 0) { }
        if (c == '/' && l->src[l->pos + 1] == '/') {
            while (l_peek(l) != '\0' && l_peek(l) != '\n') { l->pos++; l->col++; }
            continue;
        }
        if (c == '/' && l->src[l->pos + 1] == '*') {
            l->pos += 2; l->col += 2;
            while (l_peek(l) != '\0' && !(l_peek(l) == '*' && l->src[l->pos + 1] == '/')) {
                if (l_peek(l) == '\n') { l->line++; l->col = 1; } else l->col++;
                l->pos++;
            }
            if (l_peek(l) != '\0') { l->pos += 2; l->col += 2; }
            continue;
        }
        break;
    }

    Token t;
    memset(&t, 0, sizeof(t));
    t.line = l->line;
    t.col = l->col;
    char c = l_peek(l);
    if (c == '\0') { t.kind = T_EOF; return t; }

    if (isalpha((unsigned char)c) || c == '_') {
        size_t i = 0;
        while ((isalnum((unsigned char)l_peek(l)) || l_peek(l) == '_') && i < MAX_TOK - 1) {
            t.text[i++] = (char)l_peek(l);
            l->pos++; l->col++;
        }
        t.text[i] = '\0';
        t.kind = T_ID;
        return t;
    }
    if (isdigit((unsigned char)c) || (c == '.' && isdigit((unsigned char)l->src[l->pos+1]))) {
        size_t i = 0;
        int dot = 0;
        while ((isdigit((unsigned char)l_peek(l)) || l_peek(l) == '.') && i < MAX_TOK - 1) {
            if (l_peek(l) == '.') dot = 1;
            t.text[i++] = (char)l_peek(l);
            l->pos++; l->col++;
        }
        t.text[i] = '\0';
        if (dot) { t.kind = T_FLOAT; t.fval = atof(t.text); }
        else     { t.kind = T_INT;   t.ival = atoi(t.text); }
        return t;
    }
    if (c == '"') {
        l->pos++; l->col++;
        size_t i = 0;
        while (l_peek(l) != '\0' && l_peek(l) != '"' && i < sizeof(t.text) - 1) {
            char ch = l_peek(l);
            if (ch == '\\' && l->src[l->pos + 1] != '\0') {
                l->pos++; l->col++;
                char e = l_peek(l);
                ch = (e == 'n') ? '\n' : (e == 't') ? '\t' : e;
            }
            t.text[i++] = ch;
            l->pos++; l->col++;
        }
        if (l_peek(l) == '"') { l->pos++; l->col++; }
        t.text[i] = '\0';
        t.kind = T_STR;
        return t;
    }

    l->pos++; l->col++;
    t.text[0] = c; t.text[1] = '\0';
    switch (c) {
    case '(': t.kind = T_LP; break;
    case ')': t.kind = T_RP; break;
    case '[': t.kind = T_LB; break;
    case ']': t.kind = T_RB; break;
    case '{': t.kind = T_LC; break;
    case '}': t.kind = T_RC; break;
    case ',': t.kind = T_COMMA; break;
    case ';': t.kind = T_SEMI; break;
    case ':': t.kind = T_COLON; break;
    case '.': t.kind = T_DOT; break;
    case '?': t.kind = T_QUEST; break;
    case '+':
        if (l_peek(l) == '=') { t.kind = T_PLUSEQ; l->pos++; l->col++; }
        else t.kind = T_PLUS;
        break;
    case '-':
        if (l_peek(l) == '=') { t.kind = T_MINEQ; l->pos++; l->col++; }
        else t.kind = T_MINUS;
        break;
    case '*':
        if (l_peek(l) == '=') { t.kind = T_STAREQ; l->pos++; l->col++; }
        else t.kind = T_STAR;
        break;
    case '/':
        if (l_peek(l) == '=') { t.kind = T_SLASHEQ; l->pos++; l->col++; }
        else t.kind = T_SLASH;
        break;
    case '%': t.kind = T_PERCENT; break;
    case '=':
        if (l_peek(l) == '=') { t.kind = T_EQ; l->pos++; l->col++; }
        else t.kind = T_ASSIGN;
        break;
    case '!':
        if (l_peek(l) == '=') { t.kind = T_NE; l->pos++; l->col++; }
        else t.kind = T_BANG;
        break;
    case '<':
        if (l_peek(l) == '=') { t.kind = T_LE; l->pos++; l->col++; }
        else t.kind = T_LT;
        break;
    case '>':
        if (l_peek(l) == '=') { t.kind = T_GE; l->pos++; l->col++; }
        else t.kind = T_GT;
        break;
    case '&': t.kind = T_AMP; break;
    case '|': t.kind = T_PIPE; break;
    case '^': t.kind = T_CARET; break;
    case '~': t.kind = T_TILDE; break;
    default:  t.kind = T_ID; break;
    }
    return t;
}

static void lex_advance(Lex *l) { l->cur = lex_next(l); }

/* ============================== Fehler ============================== */

static void error_at(int line, const char *fmt, ...)
{
    char msg[MAX_ERR];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    fprintf(stderr, "gc: Zeile %d: Fehler: %s\n", line, msg);
    exit(1);
}

static void put_bundle_u32(FILE *f, uint32_t v)
{
    fwrite(&v, 4, 1, f);
}

static void put_bundle_u64(FILE *f, uint64_t v)
{
    fwrite(&v, 8, 1, f);
}

static char *read_entire_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[IGA] Kann Datei nicht öffnen: %s (%s)\n",
                path, strerror(errno));
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long len = ftell(f);
    if (len < 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    char *buf = (char *)malloc((size_t)len + 1);
    if (!buf) {
        fclose(f);
        fprintf(stderr, "[IGA] Kein Speicher für %s\n", path);
        return NULL;
    }
    if (fread(buf, 1, (size_t)len, f) != (size_t)len) {
        fclose(f);
        free(buf);
        fprintf(stderr, "[IGA] Lesefehler: %s\n", path);
        return NULL;
    }
    fclose(f);
    buf[len] = '\0';
    if (size) *size = (size_t)len;
    return buf;
}

static int resolve_relative_path(const char *source_path, const char *asset_path,
                                 char *resolved, size_t resolved_size)
{
    if (asset_path[0] == '/' ||
        (asset_path[0] != '\0' && asset_path[1] == ':')) {
        snprintf(resolved, resolved_size, "%s", asset_path);
        return 0;
    }
    const char *slash = strrchr(source_path, '/');
    if (!slash) {
        snprintf(resolved, resolved_size, "%s", asset_path);
    } else {
        size_t dir_len = (size_t)(slash - source_path);
        if (dir_len + 1 + strlen(asset_path) >= resolved_size) return -1;
        memcpy(resolved, source_path, dir_len + 1);
        resolved[dir_len + 1] = '\0';
        strcat(resolved, asset_path);
    }
    return 0;
}

static int scan_incbin_directives(const char *source_path)
{
    size_t source_size = 0;
    char *source = read_entire_file(source_path, &source_size);
    if (!source) return 1;
    (void)source_size;

    char *line = source;
    int line_no = 1;
    while (*line) {
        char *end = strchr(line, '\n');
        if (end) *end = '\0';

        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (strncmp(p, "incbin", 6) == 0 &&
            (p[6] == ' ' || p[6] == '\t')) {
            p += 6;
            while (*p == ' ' || *p == '\t') p++;

            char name[ASSET_NAME_LEN];
            char path[1024];
            char *comma = strchr(p, ',');
            if (!comma) {
                fprintf(stderr, "%s:%d: Fehler: Syntax ist incbin NAME, \"PFAD\"\n",
                        source_path, line_no);
                free(source);
                return 1;
            }
            *comma = '\0';
            while (*p == ' ' || *p == '\t') p++;
            char *name_end = p + strlen(p);
            while (name_end > p &&
                   (name_end[-1] == ' ' || name_end[-1] == '\t'))
                name_end--;
            if (name_end == p || (size_t)(name_end - p) >= sizeof(name)) {
                fprintf(stderr, "%s:%d: Fehler: Ungueltiger incbin-Name\n",
                        source_path, line_no);
                free(source);
                return 1;
            }
            memcpy(name, p, (size_t)(name_end - p));
            name[name_end - p] = '\0';

            p = comma + 1;
            while (*p == ' ' || *p == '\t') p++;
            if (*p != '"') {
                fprintf(stderr, "%s:%d: Fehler: incbin-Pfad muss in Anfuehrungszeichen stehen\n",
                        source_path, line_no);
                free(source);
                return 1;
            }
            p++;
            char *quote = strchr(p, '"');
            if (!quote) {
                fprintf(stderr, "%s:%d: Fehler: Schliessendes Anfuehrungszeichen fehlt\n",
                        source_path, line_no);
                free(source);
                return 1;
            }
            *quote = '\0';
            if (nassets >= MAX_ASSETS) {
                fprintf(stderr, "[IGA] Zu viele incbin-Assets (max. %d)\n", MAX_ASSETS);
                free(source);
                return 1;
            }
            if (resolve_relative_path(source_path, p, path, sizeof(path)) != 0) {
                fprintf(stderr, "%s:%d: Fehler: Asset-Pfad ist zu lang\n",
                        source_path, line_no);
                free(source);
                return 1;
            }
            Asset *a = &assets[nassets++];
            snprintf(a->name, sizeof(a->name), "%s", name);
            snprintf(a->path, sizeof(a->path), "%s", path);

            FILE *af = fopen(path, "rb");
            if (!af) {
                fprintf(stderr, "%s:%d: Fehler: incbin-Datei nicht gefunden: %s\n",
                        source_path, line_no, path);
                free(source);
                return 1;
            }
            if (fseek(af, 0, SEEK_END) != 0) {
                fclose(af);
                free(source);
                return 1;
            }
            long size = ftell(af);
            if (size < 0) {
                fclose(af);
                free(source);
                return 1;
            }
            rewind(af);
            a->data = (unsigned char *)malloc(size ? (size_t)size : 1);
            if (!a->data) {
                fclose(af);
                fprintf(stderr, "[IGA] Kein Speicher fuer Asset %s\n", path);
                free(source);
                return 1;
            }
            if (size > 0 && fread(a->data, 1, (size_t)size, af) != (size_t)size) {
                fclose(af);
                fprintf(stderr, "%s:%d: Fehler: Asset konnte nicht gelesen werden: %s\n",
                        source_path, line_no, path);
                free(source);
                return 1;
            }
            fclose(af);
            a->size = (size_t)size;
        }

        if (!end) break;
        *end = '\n';
        line = end + 1;
        line_no++;
    }

    free(source);
    return 0;
}

static int write_gpu_kernel_bundle(const char *out_path,
                                   const char *machine_path)
{
    unsigned char *machine = NULL;
    size_t machine_size = 0;
    if (machine_path) {
        char *buf = read_entire_file(machine_path, &machine_size);
        if (!buf) return 1;
        machine = (unsigned char *)buf;
    }

    FILE *f = fopen(out_path, "wb");
    if (!f) {
        fprintf(stderr, "[IGA] Kann Ausgabe nicht schreiben: %s (%s)\n",
                out_path, strerror(errno));
        free(machine);
        return 1;
    }
    fwrite("GPK1", 1, 4, f);
    put_bundle_u32(f, 16);
    put_bundle_u32(f, (uint32_t)machine_size);
    put_bundle_u32(f, (uint32_t)nassets);
    if (machine_size > 0) fwrite(machine, 1, machine_size, f);

    uint64_t payload_offset = 16u + (uint64_t)machine_size +
                               80u * (uint64_t)nassets;
    for (int i = 0; i < nassets; i++) {
        char name[ASSET_NAME_LEN];
        memset(name, 0, sizeof(name));
        memcpy(name, assets[i].name, ASSET_NAME_LEN);
        fwrite(name, 1, sizeof(name), f);
        put_bundle_u64(f, payload_offset);
        put_bundle_u64(f, (uint64_t)assets[i].size);
        payload_offset += (uint64_t)assets[i].size;
    }
    for (int i = 0; i < nassets; i++)
        if (assets[i].size > 0)
            fwrite(assets[i].data, 1, assets[i].size, f);

    if (fclose(f) != 0) {
        fprintf(stderr, "[IGA] Fehler beim Abschluss von %s\n", out_path);
        free(machine);
        return 1;
    }
    free(machine);
    printf("[IGA] GPU-Kernel-Bundle geschrieben: %s (%zu Code-, %d Asset-Bloecke)\n",
           out_path, machine_size, nassets);
    return 0;
}

static int run_iga(const char *asm_path, const char *out_path)
{
    const char *iga = getenv("IGA");
    if (!iga || !*iga) iga = "iga64";
    const char *platform = getenv("IGA_PLATFORM");
    if (!platform || !*platform) platform = "gen9.5";

    pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "[IGA] fork fehlgeschlagen: %s\n", strerror(errno));
        return 1;
    }
    if (pid == 0) {
        execlp(iga, iga, "-p", platform, "-o", out_path, asm_path, (char *)NULL);
        fprintf(stderr, "[IGA] Kann IGA nicht starten ('%s'): %s\n",
                iga, strerror(errno));
        _exit(127);
    }

    int status;
    if (waitpid(pid, &status, 0) < 0) {
        fprintf(stderr, "[IGA] Warten auf IGA fehlgeschlagen: %s\n",
                strerror(errno));
        return 1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "[IGA] Assembly fehlgeschlagen (%s, Plattform %s)\n",
                asm_path, platform);
        return 1;
    }
    printf("[IGA] Gen9.5-Maschinencode geschrieben: %s\n", out_path);
    return 0;
}

/* ============================== AST ============================== */

enum {
    EX_NUM_F = 0, EX_NUM_I, EX_NUM_S, EX_VAR,
    EX_BIN, EX_UN, EX_ASSIGN, EX_CALL, EX_MEMBER, EX_INDEX, EX_SWIZZLE
};

typedef struct Expr Expr;
struct Expr {
    int kind;
    Type *ty;
    int line;
    union {
        float fv;
        int iv;
        int sid;
        char name[MAX_ID];
        struct { Expr *l, *r; int op; } bin;
        struct { Expr *e; int op; } un;
        struct { Expr *obj; char field[MAX_ID]; } mem;
        struct { Expr *obj; Expr *idx; } idx;
        struct { Expr *obj; char sw[8]; } swz;
        struct { char name[MAX_ID]; Expr **args; int n; } call;
    } u;
};

enum {
    ST_DECL = 0, ST_EXPR, ST_IF, ST_FOR, ST_WHILE, ST_RETURN,
    ST_BLOCK, ST_BREAK, ST_CONTINUE
};

typedef struct Stmt Stmt;
struct Stmt {
    int kind;
    int line;
    union {
        struct { Type *ty; char name[MAX_ID]; Expr *init; int arrlen; } decl;
        Expr *expr;
        struct { Expr *cond; Stmt *th, *el; } ifs;
        struct { Stmt *init; Expr *cond, *inc; Stmt *body; } forw;
        struct { Expr *cond; Stmt *body; } wh;
        Expr *ret;
        struct { Stmt **list; int n, cap; } block;
    } u;
};

static Expr *new_expr(int kind, int line)
{
    Expr *e = calloc(1, sizeof(Expr));
    e->kind = kind;
    e->line = line;
    return e;
}
static Stmt *new_stmt(int kind, int line)
{
    Stmt *s = calloc(1, sizeof(Stmt));
    s->kind = kind;
    s->line = line;
    return s;
}

/* ============================== Symbole ============================== */

enum { S_GLOBAL, S_LOCAL, S_PARAM, S_CONST, S_FUNC };

typedef struct Sym {
    char name[MAX_ID];
    Type *ty;
    int kind;
    int slot;       /* Register / global-Slot / Pool-Index */
    struct Sym *next;
} Sym;

typedef struct Scope {
    Sym *head;
    struct Scope *parent;
} Scope;

static Scope *g_scope = NULL;

static Scope *scope_push(void)
{
    Scope *s = calloc(1, sizeof(Scope));
    s->parent = g_scope;
    g_scope = s;
    return s;
}
static void scope_pop(void)
{
    Scope *s = g_scope;
    g_scope = s->parent;
    free(s);
}

static Sym *sym_add(const char *name, Type *ty, int kind, int slot)
{
    Sym *s = calloc(1, sizeof(Sym));
    snprintf(s->name, sizeof(s->name), "%s", name);
    s->ty = ty;
    s->kind = kind;
    s->slot = slot;
    s->next = g_scope ? g_scope->head : NULL;
    if (g_scope) g_scope->head = s;
    return s;
}

static Sym *sym_find_local(const char *name)
{
    for (Scope *s = g_scope; s; s = s->parent)
        for (Sym *p = s->head; p; p = p->next)
            if (strcmp(p->name, name) == 0) return p;
    return NULL;
}

/* Globale Variablen */
typedef struct {
    char name[MAX_ID];
    Type *ty;
    int slot;
    int kind;       /* S_GLOBAL / S_CONST */
    int pool;       /* bei S_CONST: Pool-Index */
    char qualifier[MAX_ID]; /* uniform/in/out/const */
} GlobalDef;

static GlobalDef globals[256];
static int nglobals = 0;

static GlobalDef *global_find(const char *name)
{
    for (int i = 0; i < nglobals; i++)
        if (strcmp(globals[i].name, name) == 0) return &globals[i];
    return NULL;
}

/* Funktionen */
typedef struct {
    char name[MAX_ID];
    Type *ret;
    char pname[8][MAX_ID];
    Type *ptype[8];
    int npar;
    Stmt *body;
    int nreg;
    unsigned ins[MAX_INS][5]; /* op, ty, a, b, c */
    int nins;
} FnDef;

static FnDef fns[256];
static int nfns = 0;

/* ============================== Parser ============================== */

static Lex g_lex;

static void advance(void) { lex_advance(&g_lex); }
static int cur(void)      { return g_lex.cur.kind; }

static int accept(int kind)
{
    if (cur() == kind) { advance(); return 1; }
    return 0;
}
static void expect(int kind, const char *what)
{
    if (cur() != kind)
        error_at(g_lex.cur.line, "erwartet %s, gefunden '%s'", what, g_lex.cur.text);
    advance();
}

static Type *parse_type(void)
{
    if (cur() != T_ID)
        error_at(g_lex.cur.line, "erwartet Typ, gefunden '%s'", g_lex.cur.text);
    const char *n = g_lex.cur.text;

    if (strcmp(n, "void") == 0)  { advance(); return ty_void(); }
    if (strcmp(n, "bool") == 0)  { advance(); return ty_bool(); }
    if (strcmp(n, "int") == 0)   { advance(); return ty_int(); }
    if (strcmp(n, "uint") == 0)  { advance(); return ty_uint(); }
    if (strcmp(n, "float") == 0) { advance(); return ty_float(); }
    if (strcmp(n, "string") == 0){ advance(); return ty_string(); }
    if (strcmp(n, "sampler2D") == 0) { advance(); return ty_sampler(); }

    struct { const char *n; int kind; int lanes; } vmap[] = {
        {"bvec2",TY_BVEC2,2},{"bvec3",TY_BVEC3,3},{"bvec4",TY_BVEC4,4},
        {"ivec2",TY_IVEC2,2},{"ivec3",TY_IVEC3,3},{"ivec4",TY_IVEC4,4},
        {"uvec2",TY_UVEC2,2},{"uvec3",TY_UVEC3,3},{"uvec4",TY_UVEC4,4},
        {"vec2", TY_VEC2, 2},{"vec3", TY_VEC3, 3},{"vec4", TY_VEC4, 4},
        {"mat2", TY_MAT2, 0},{"mat3", TY_MAT3, 0},{"mat4", TY_MAT4, 0}
    };
    for (size_t i = 0; i < sizeof(vmap)/sizeof(vmap[0]); i++) {
        if (strcmp(n, vmap[i].n) == 0) {
            advance();
            if (vmap[i].kind == TY_MAT2 || vmap[i].kind == TY_MAT3 || vmap[i].kind == TY_MAT4)
                return mk_type(vmap[i].kind, 0, NULL, -1);
            return ty_vector(vmap[i].kind, vmap[i].lanes);
        }
    }
    for (int i = 0; i < nstructs; i++) {
        if (strcmp(n, structs[i].name) == 0) { advance(); return ty_struct(i); }
    }
    error_at(g_lex.cur.line, "unbekannter Typ '%s' (nur GPU-Elementartypen erlaubt)", n);
    return NULL;
}

static int is_type_token(const char *n)
{
    static const char *types[] = {
        "void","bool","int","uint","float","string","sampler2D",
        "bvec2","bvec3","bvec4","ivec2","ivec3","ivec4",
        "uvec2","uvec3","uvec4","vec2","vec3","vec4",
        "mat2","mat3","mat4", NULL
    };
    for (int i = 0; types[i]; i++)
        if (strcmp(types[i], n) == 0) return 1;
    for (int i = 0; i < nstructs; i++)
        if (strcmp(n, structs[i].name) == 0) return 1;
    return 0;
}

static Expr *parse_expr(void);
static Stmt *parse_stmt(void);

/* ---------- Ausdruecke ---------- */

static int bin_op_token(int kind)
{
    switch (kind) {
    case T_ASSIGN: return 1;
    case T_EQ: case T_NE: case T_LT: case T_LE: case T_GT: case T_GE: return 1;
    case T_AND: return 1; case T_OR: return 1;
    case T_PLUS: case T_MINUS: return 1;
    case T_STAR: case T_SLASH: case T_PERCENT: return 1;
    }
    return 0;
}

static Expr *parse_primary(void)
{
    Expr *e = NULL;
    int line = g_lex.cur.line;

    if (cur() == T_INT) {
        e = new_expr(EX_NUM_I, line);
        e->u.iv = g_lex.cur.ival;
        advance();
        return e;
    }
    if (cur() == T_FLOAT) {
        e = new_expr(EX_NUM_F, line);
        e->u.fv = (float)g_lex.cur.fval;
        advance();
        return e;
    }
    if (cur() == T_STR) {
        e = new_expr(EX_NUM_S, line);
        e->u.sid = pool_add_string(g_lex.cur.text);
        advance();
        return e;
    }
    if (cur() == T_ID && strcmp(g_lex.cur.text, "true") == 0) {
        advance();
        e = new_expr(EX_NUM_I, line);
        e->u.iv = 1;
        return e;
    }
    if (cur() == T_ID && strcmp(g_lex.cur.text, "false") == 0) {
        advance();
        e = new_expr(EX_NUM_I, line);
        e->u.iv = 0;
        return e;
    }
    if (cur() == T_LP) {
        advance();
        e = parse_expr();
        expect(T_RP, "')'");
        return e;
    }
    if (cur() == T_ID) {
        char n[MAX_ID];
        snprintf(n, sizeof(n), "%s", g_lex.cur.text);
        advance();
        /* Funktions-/Konstruktoraufruf? */
        if (cur() == T_LP) {
            advance();
            Expr *c = new_expr(EX_CALL, line);
            snprintf(c->u.call.name, sizeof(c->u.call.name), "%s", n);
            c->u.call.args = NULL;
            c->u.call.n = 0;
            if (cur() != T_RP) {
                for (;;) {
                    Expr *a = parse_expr();
                    c->u.call.args = realloc(c->u.call.args,
                                             sizeof(Expr *) * (size_t)(c->u.call.n + 1));
                    c->u.call.args[c->u.call.n++] = a;
                    if (!accept(T_COMMA)) break;
                }
            }
            expect(T_RP, "')'");
            return c;
        }
        e = new_expr(EX_VAR, line);
        snprintf(e->u.name, sizeof(e->u.name), "%s", n);
        return e;
    }
    error_at(g_lex.cur.line, "unerwartetes Token '%s' im Ausdruck", g_lex.cur.text);
    return NULL;
}

static int swizzle_mask(const char *s)
{
    int m = 0;
    for (const char *p = s; *p; p++) {
        int bit = -1;
        if (*p == 'x' || *p == 'r') bit = 0;
        else if (*p == 'y' || *p == 'g') bit = 1;
        else if (*p == 'z' || *p == 'b') bit = 2;
        else if (*p == 'w' || *p == 'a') bit = 3;
        if (bit < 0) return -1;
        m = (m << 2) | bit;
    }
    return m;
}

static Expr *parse_postfix(Expr *obj)
{
    for (;;) {
        int line = g_lex.cur.line;
        if (accept(T_DOT)) {
            if (cur() != T_ID)
                error_at(line, "Feldname nach '.' erwartet");
            const char *f = g_lex.cur.text;
            int m = swizzle_mask(f);
            if (m >= 0) {
                Expr *e = new_expr(EX_SWIZZLE, line);
                e->u.swz.obj = obj;
                snprintf(e->u.swz.sw, sizeof(e->u.swz.sw), "%.4s", f);
                obj = e;
                advance();
                continue;
            }
            Expr *e = new_expr(EX_MEMBER, line);
            e->u.mem.obj = obj;
            snprintf(e->u.mem.field, sizeof(e->u.mem.field), "%s", f);
            obj = e;
            advance();
            continue;
        }
        if (accept(T_LB)) {
            Expr *idx = parse_expr();
            expect(T_RB, "']'");
            Expr *e = new_expr(EX_INDEX, line);
            e->u.idx.obj = obj;
            e->u.idx.idx = idx;
            obj = e;
            continue;
        }
        break;
    }
    return obj;
}

static Expr *parse_unary(void)
{
    int line = g_lex.cur.line;
    if (cur() == T_MINUS || cur() == T_BANG || cur() == T_TILDE) {
        int op = cur();
        advance();
        Expr *e = new_expr(EX_UN, line);
        e->u.un.op = op;
        e->u.un.e = parse_unary();
        return e;
    }
    Expr *obj = parse_primary();
    return parse_postfix(obj);
}

static Expr *parse_bin(int min_prec)
{
    Expr *l = parse_unary();
    static const int prec[] = {
        [T_OR] = 1, [T_AND] = 2,
        [T_EQ] = 3, [T_NE] = 3,
        [T_LT] = 4, [T_LE] = 4, [T_GT] = 4, [T_GE] = 4,
        [T_PLUS] = 5, [T_MINUS] = 5,
        [T_STAR] = 6, [T_SLASH] = 6, [T_PERCENT] = 6
    };
    while (bin_op_token(cur()) && prec[cur()] >= min_prec) {
        int op = cur();
        int p = prec[op];
        advance();
        Expr *r = parse_bin(p + 1);
        Expr *b = new_expr(EX_BIN, l->line);
        b->u.bin.l = l;
        b->u.bin.r = r;
        b->u.bin.op = op;
        l = b;
    }
    if (cur() == T_ASSIGN) {
        advance();
        Expr *r = parse_expr();
        Expr *a = new_expr(EX_ASSIGN, l->line);
        a->u.bin.l = l;
        a->u.bin.r = r;
        a->u.bin.op = T_ASSIGN;
        return a;
    }
    return l;
}

static Expr *parse_expr(void)
{
    Expr *e = parse_bin(1);
    if (accept(T_QUEST)) {
        Expr *th = parse_expr();
        expect(T_COLON, "':' im Ternary");
        Expr *el = parse_expr();
        Expr *t = new_expr(EX_BIN, e->line);
        t->u.bin.op = T_QUEST;
        t->u.bin.l = e;
        /* r = (th, el) ueber zwei Zweige ue binaeren Knoten abbilden */
        Expr *r = new_expr(EX_BIN, th->line);
        r->u.bin.op = T_COLON;
        r->u.bin.l = th;
        r->u.bin.r = el;
        t->u.bin.r = r;
        return t;
    }
    return e;
}

/* ---------- Anweisungen ---------- */

static Stmt *parse_block_body(void)
{
    Stmt *b = new_stmt(ST_BLOCK, g_lex.cur.line);
    expect(T_LC, "'{'");
    scope_push();
    while (!accept(T_RC)) {
        if (cur() == T_EOF) error_at(g_lex.cur.line, "Dateiende innerhalb Block");
        Stmt *s = parse_stmt();
        b->u.block.list = realloc(b->u.block.list,
                                  sizeof(Stmt *) * (size_t)(b->u.block.n + 1));
        b->u.block.list[b->u.block.n++] = s;
    }
    scope_pop();
    return b;
}

static Stmt *parse_decl_stmt(void)
{
    int line = g_lex.cur.line;
    Type *ty = parse_type();
    if (cur() != T_ID) error_at(line, "Variablenname erwartet");
    char name[MAX_ID];
    snprintf(name, sizeof(name), "%s", g_lex.cur.text);
    advance();

    Stmt *s = new_stmt(ST_DECL, line);
    s->u.decl.ty = ty;
    snprintf(s->u.decl.name, sizeof(s->u.decl.name), "%s", name);
    s->u.decl.arrlen = 0;
    s->u.decl.init = NULL;

    if (accept(T_LB)) {
        if (cur() == T_INT) { s->u.decl.arrlen = g_lex.cur.ival; advance(); }
        expect(T_RB, "']'");
    }
    if (accept(T_ASSIGN)) {
        s->u.decl.init = parse_expr();
    }
    accept(T_SEMI);
    return s;
}

static Stmt *parse_stmt(void)
{
    int line = g_lex.cur.line;

    if (cur() == T_LC) return parse_block_body();

    if (cur() == T_ID && is_type_token(g_lex.cur.text)) return parse_decl_stmt();

    if (cur() == T_ID && strcmp(g_lex.cur.text, "if") == 0) {
        advance();
        expect(T_LP, "'(' nach if");
        Expr *c = parse_expr();
        expect(T_RP, "')'");
        Stmt *th = parse_stmt();
        Stmt *el = NULL;
        if (cur() == T_ID && strcmp(g_lex.cur.text, "else") == 0) {
            advance();
            el = parse_stmt();
        }
        Stmt *s = new_stmt(ST_IF, line);
        s->u.ifs.cond = c; s->u.ifs.th = th; s->u.ifs.el = el;
        return s;
    }
    if (cur() == T_ID && strcmp(g_lex.cur.text, "while") == 0) {
        advance();
        expect(T_LP, "'(' nach while");
        Expr *c = parse_expr();
        expect(T_RP, "')'");
        Stmt *body = parse_stmt();
        Stmt *s = new_stmt(ST_WHILE, line);
        s->u.wh.cond = c; s->u.wh.body = body;
        return s;
    }
    if (cur() == T_ID && strcmp(g_lex.cur.text, "for") == 0) {
        advance();
        expect(T_LP, "'(' nach for");
        Stmt *init = NULL;
        if (cur() != T_SEMI) {
            if (is_type_token(g_lex.cur.text)) init = parse_decl_stmt();
            else {
                Expr *e = parse_expr();
                accept(T_SEMI);
                init = new_stmt(ST_EXPR, line);
                init->u.expr = e;
            }
        } else accept(T_SEMI);
        Expr *cond = NULL;
        if (cur() != T_SEMI) cond = parse_expr();
        expect(T_SEMI, "';' in for");
        Expr *inc = NULL;
        if (cur() != T_RP) inc = parse_expr();
        expect(T_RP, "')' nach for");
        Stmt *body = parse_stmt();
        Stmt *s = new_stmt(ST_FOR, line);
        s->u.forw.init = init; s->u.forw.cond = cond;
        s->u.forw.inc = inc; s->u.forw.body = body;
        return s;
    }
    if (cur() == T_ID && strcmp(g_lex.cur.text, "return") == 0) {
        advance();
        Stmt *s = new_stmt(ST_RETURN, line);
        if (cur() != T_SEMI && cur() != T_RC) s->u.ret = parse_expr();
        accept(T_SEMI);
        return s;
    }
    if (cur() == T_ID && strcmp(g_lex.cur.text, "break") == 0) {
        advance(); accept(T_SEMI);
        return new_stmt(ST_BREAK, line);
    }
    if (cur() == T_ID && strcmp(g_lex.cur.text, "continue") == 0) {
        advance(); accept(T_SEMI);
        return new_stmt(ST_CONTINUE, line);
    }

    Expr *e = parse_expr();
    accept(T_SEMI);
    Stmt *s = new_stmt(ST_EXPR, line);
    s->u.expr = e;
    return s;
}

/* ---------- Top-Level ---------- */

static void parse_struct(void)
{
    advance(); /* struct */
    if (cur() != T_ID) error_at(g_lex.cur.line, "Strukturname erwartet");
    int sid = nstructs++;
    snprintf(structs[sid].name, sizeof(structs[sid].name), "%s", g_lex.cur.text);
    advance();
    expect(T_LC, "'{' nach struct");
    int off = 0;
    while (cur() != T_RC) {
        Type *ty = parse_type();
        if (cur() != T_ID) error_at(g_lex.cur.line, "Member-Name erwartet");
        int m = structs[sid].nmem;
        snprintf(structs[sid].mname[m], MAX_ID, "%s", g_lex.cur.text);
        advance();
        structs[sid].mtype[m] = ty;
        structs[sid].moff[m] = off;
        off += type_size(ty);
        structs[sid].nmem++;
        accept(T_SEMI);
    }
    expect(T_RC, "'}'");
}

static void parse_global(void)
{
    char qual[MAX_ID] = "";
    if (cur() == T_ID && (strcmp(g_lex.cur.text,"const")==0 ||
                          strcmp(g_lex.cur.text,"uniform")==0 ||
                          strcmp(g_lex.cur.text,"in")==0 ||
                          strcmp(g_lex.cur.text,"out")==0)) {
        snprintf(qual, sizeof(qual), "%s", g_lex.cur.text);
        advance();
    }
    Type *ty = parse_type();
    if (cur() != T_ID) error_at(g_lex.cur.line, "Globale Variable erwartet");
    char name[MAX_ID];
    snprintf(name, sizeof(name), "%s", g_lex.cur.text);
    advance();
    int arrlen = 0;
    if (accept(T_LB)) {
        if (cur() == T_INT) { arrlen = g_lex.cur.ival; advance(); }
        expect(T_RB, "']'");
        ty = ty_array(ty, arrlen);
    }
    Expr *init = NULL;
    if (accept(T_ASSIGN)) init = parse_expr();

    GlobalDef *g = &globals[nglobals++];
    snprintf(g->name, sizeof(g->name), "%s", name);
    g->ty = ty;
    g->slot = nglobals - 1;
    g->kind = (strcmp(qual, "const") == 0) ? S_CONST : S_GLOBAL;
    snprintf(g->qualifier, sizeof(g->qualifier), "%s", qual);
    g->pool = -1;
    if (init && init->kind == EX_NUM_S && ty->kind == TY_STRING) {
        g->pool = init->u.sid;
        g->kind = S_CONST;
    }
    accept(T_SEMI);
}

static void parse_function(void)
{
    Type *ret = parse_type();
    if (cur() != T_ID) error_at(g_lex.cur.line, "Funktionsname erwartet");
    if (nfns >= 256) error_at(g_lex.cur.line,
                              "zu viele GPU-C-Funktionen (max. 256)");
    FnDef *f = &fns[nfns++];
    memset(f, 0, sizeof(*f));
    snprintf(f->name, sizeof(f->name), "%s", g_lex.cur.text);
    f->ret = ret;
    advance();
    expect(T_LP, "'(' bei Funktion");
    scope_push();
    while (cur() != T_RP) {
        Type *pt = parse_type();
        if (cur() != T_ID) error_at(g_lex.cur.line, "Parametername erwartet");
        int p = f->npar;
        snprintf(f->pname[p], sizeof(f->pname[p]), "%s", g_lex.cur.text);
        f->ptype[p] = pt;
        advance();
        sym_add(f->pname[p], pt, S_PARAM, p);
        f->npar++;
        if (!accept(T_COMMA)) break;
    }
    expect(T_RP, "')' nach Parametern");
    f->body = parse_block_body();
}

static void parse_program(void)
{
    advance();
    while (cur() != T_EOF) {
        if (accept(T_SEMI)) continue;
        if (cur() == T_ID && strcmp(g_lex.cur.text, "incbin") == 0) {
            advance();
            if (cur() != T_ID)
                error_at(g_lex.cur.line, "incbin: Asset-Name erwartet");
            advance();
            if (!accept(T_COMMA))
                error_at(g_lex.cur.line, "incbin: Komma zwischen Name und Pfad erwartet");
            if (cur() != T_STR)
                error_at(g_lex.cur.line, "incbin: Dateipfad als String erwartet");
            advance();
            if (cur() == T_SEMI) advance();
            continue;
        }
        if (cur() == T_ID && strcmp(g_lex.cur.text, "struct") == 0) {
            parse_struct();
            continue;
        }
        /* Funktion oder globale Deklaration: naechster Token nach Typ ist Name;
           Funktionen haben '(' nach dem Namen, Globale ';' oder '='/'['. */
        if (cur() != T_ID)
            error_at(g_lex.cur.line, "Top-Level: unerwartetes Token '%s'", g_lex.cur.text);

        /* Vorschau: nach Typ + Name folgt '(' -> Funktion, sonst globale Deklaration. */
        Lex tmp = g_lex;
        advance(); /* Typ-Qualifier/Typ */
        if (cur() != T_ID) error_at(g_lex.cur.line, "Name erwartet");
        advance();
        if (cur() == T_LP) {
            g_lex = tmp;
            parse_function();
        } else {
            g_lex = tmp;
            parse_global();
        }
    }
}

/* ============================== Codegen / Typcheck ============================== */

enum {
    OP_NOP = 0, OP_CONST_F, OP_CONST_I, OP_CONST_S,
    OP_VAR, OP_STORE, OP_MEMBER, OP_INDEX, OP_SWIZZLE,
    OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MOD, OP_NEG, OP_NOT,
    OP_EQ, OP_NE, OP_LT, OP_LE, OP_GT, OP_GE,
    OP_AND, OP_OR, OP_CALL, OP_BUILTIN, OP_RETURN, OP_COPY
};

static int builtin_id(const char *name)
{
    static const char *names[] = {
        /* Mathematik / Farbe */
        "dot","cross","length","normalize","mix","clamp","smoothstep",
        "fract","min","max","abs","sin","cos","texture","note",
        /* 2D-Shapes */
        "fill","clear","point","putpixel","line","rect","circle","triangle",
        /* Bitmap-Puffer */
        "bitmap","setpixel","getpixel","blit",
        /* Text */
        "printxy",
        /* Filter / Kamera / Ansicht / Stift */
        "sobel","gauss","hadamard","ghost",
        "camerapos","camera","zoom","zoomat",
        "pen","brush",
        /* Eingabe / Video / Farbmodell */
        "mousepos","wheel","video","hsvacolor",
        /* Zeit- und Morphing-Funktionen */
        "getticks","time","alphamorph",
        /* Framebuffer-/Farb-Hilfsbuiltins */
        "alphablend","packcolor",
        NULL
    };
    for (int i = 0; names[i]; i++)
        if (strcmp(names[i], name) == 0) return i;
    return -1;
}

static FnDef *cur_fn = NULL;

static void emit(int op, int ty, int a, int b, int c)
{
    if (cur_fn->nins >= MAX_INS) error_at(0, "zu viele IR-Instruktionen");
    cur_fn->ins[cur_fn->nins][0] = (unsigned)op;
    cur_fn->ins[cur_fn->nins][1] = (unsigned)ty;
    cur_fn->ins[cur_fn->nins][2] = (unsigned)a;
    cur_fn->ins[cur_fn->nins][3] = (unsigned)b;
    cur_fn->ins[cur_fn->nins][4] = (unsigned)c;
    cur_fn->nins++;
}

static int new_reg(Type *ty)
{
    (void)ty;
    int r = cur_fn->nreg++;
    if (r >= MAX_REG) error_at(0, "zu viele virtuelle Register");
    return r;
}

static int numeric_kind(Type *t)
{
    if (!t) return 0;
    return t->kind == TY_INT || t->kind == TY_UINT || t->kind == TY_FLOAT ||
           ty_is_vector(t->kind);
}

static Type *bin_result_type(Type *a, Type *b, int line)
{
    if (type_equal(a, b)) return a;
    int av = ty_is_vector(a->kind), bv = ty_is_vector(b->kind);
    if (av && ty_is_scalar(b->kind)) return a;
    if (bv && ty_is_scalar(a->kind)) return b;
    if (ty_is_scalar(a->kind) && ty_is_scalar(b->kind)) {
        if (a->kind == TY_FLOAT || b->kind == TY_FLOAT) return ty_float();
        if (a->kind == TY_UINT  || b->kind == TY_UINT)  return ty_uint();
        return ty_int();
    }
    error_at(line, "inkompatible Operanden %s und %s",
             type_name(a), type_name(b));
    return NULL;
}

static int gen_expr(Expr *e);

static int gen_expr(Expr *e)
{
    switch (e->kind) {
    case EX_NUM_F: {
        int c = pool_add_float(e->u.fv);
        int r = new_reg(ty_float());
        emit(OP_CONST_F, TY_FLOAT, c, 0, 0);
        e->ty = ty_float();
        return r;
    }
    case EX_NUM_I: {
        int c = pool_add_int(e->u.iv);
        int r = new_reg(ty_int());
        emit(OP_CONST_I, TY_INT, c, 0, 0);
        e->ty = ty_int();
        return r;
    }
    case EX_NUM_S: {
        int r = new_reg(ty_string());
        emit(OP_CONST_S, TY_STRING, e->u.sid, 0, 0);
        e->ty = ty_string();
        return r;
    }
    case EX_VAR: {
        Sym *s = sym_find_local(e->u.name);
        if (s) {
            e->ty = s->ty;
            int r = new_reg(s->ty);
            emit(OP_VAR, s->ty->kind, s->slot, 0, 0);
            return r;
        }
        GlobalDef *g = global_find(e->u.name);
        if (g) {
            e->ty = g->ty;
            int r = new_reg(g->ty);
            if (g->kind == S_CONST && g->pool >= 0)
                emit(OP_CONST_S, TY_STRING, g->pool, 0, 0);
            else
                emit(OP_VAR, g->ty->kind, g->slot, 0, 0);
            return r;
        }
        error_at(e->line, "unbekannte Variable '%s'", e->u.name);
        return 0;
    }
    case EX_BIN: {
        int l = gen_expr(e->u.bin.l);
        int r = gen_expr(e->u.bin.r);
        Type *lt = e->u.bin.l->ty;
        Type *rt = e->u.bin.r->ty;
        int op = e->u.bin.op;
        if (op == T_QUEST || op == T_COLON) {
            /* Ternary: linker Zweig Bedingung, r ein {th, el}-Knoten */
            Expr *th = e->u.bin.r->u.bin.l;
            Expr *el = e->u.bin.r->u.bin.r;
            int a = gen_expr(th);
            gen_expr(el);
            e->ty = th->ty;
            int rr = new_reg(e->ty);
            emit(OP_COPY, e->ty->kind, a, 0, 0);
            (void)l; (void)r;
            return rr;
        }
        if (op == T_EQ || op == T_NE || op == T_LT || op == T_LE ||
            op == T_GT || op == T_GE || op == T_AND || op == T_OR) {
            e->ty = ty_bool();
            int rr = new_reg(ty_bool());
            int iop = op == T_EQ ? OP_EQ : op == T_NE ? OP_NE :
                      op == T_LT ? OP_LT : op == T_LE ? OP_LE :
                      op == T_GT ? OP_GT : op == T_GE ? OP_GE :
                      op == T_AND ? OP_AND : OP_OR;
            emit(iop, TY_BOOL, l, r, 0);
            return rr;
        }
        if (!numeric_kind(lt) || !numeric_kind(rt))
            error_at(e->line, "arithmetische Operation nur auf numerischen GPU-Typen");
        Type *rt2 = bin_result_type(lt, rt, e->line);
        e->ty = rt2;
        int rr = new_reg(rt2);
        int iop = op == T_PLUS ? OP_ADD : op == T_MINUS ? OP_SUB :
                  op == T_STAR ? OP_MUL : op == T_SLASH ? OP_DIV : OP_MOD;
        emit(iop, rt2->kind, l, r, 0);
        return rr;
    }
    case EX_ASSIGN: {
        int r = gen_expr(e->u.bin.r);
        e->ty = e->u.bin.l->ty ? e->u.bin.l->ty : e->u.bin.r->ty;
        Sym *s = sym_find_local(e->u.bin.l->u.name);
        if (s) { emit(OP_STORE, s->ty->kind, s->slot, r, 0); return r; }
        GlobalDef *g = global_find(e->u.bin.l->u.name);
        if (g) { emit(OP_STORE, g->ty->kind, g->slot, r, 0); return r; }
        emit(OP_STORE, e->ty->kind, r, 0, 0);
        return r;
    }
    case EX_UN: {
        int v = gen_expr(e->u.un.e);
        e->ty = e->u.un.e->ty;
        int rr = new_reg(e->ty);
        if (e->u.un.op == T_MINUS) emit(OP_NEG, e->ty->kind, v, 0, 0);
        else if (e->u.un.op == T_BANG) { e->ty = ty_bool(); emit(OP_NOT, TY_BOOL, v, 0, 0); }
        else emit(OP_COPY, e->ty->kind, v, 0, 0);
        return rr;
    }
    case EX_CALL: {
        int bid = builtin_id(e->u.call.name);
        if (bid >= 0) {
            int args[8];
            int na = e->u.call.n < 8 ? e->u.call.n : 8;
            for (int i = 0; i < na; i++) args[i] = gen_expr(e->u.call.args[i]);
            Type *ret = ty_float();
            /* texture/getpixel -> vec4; bitmap -> int-Ref; camerapos -> vec3;
               pen -> vec4; Filter/Kamera/Zoom ohne Rückgabewert */
            if (bid == 13 || bid == 25 || bid == 38 || bid == 43 ||
                bid == 46 || bid == 47 || bid == 48)
                ret = ty_vector(TY_VEC4, 4);
            else if (bid == 34) ret = ty_vector(TY_VEC3, 3);
            else if (bid == 40) ret = ty_vector(TY_VEC2, 2);
            else if (bid == 23 || bid == 42) ret = ty_int();
            else if (bid == 14 || (bid >= 15 && bid <= 22) ||
                     bid == 24 || bid == 26 || bid == 27 ||
                     (bid >= 30 && bid <= 33) || bid == 35 || bid == 37)
                ret = ty_void();
            else if (bid == 3 || bid == 4 || bid == 5 || bid == 7 ||
                     bid == 8 || bid == 9 || bid == 10 ||
                     bid == 11 || bid == 12)
                ret = e->u.call.n ? e->u.call.args[0]->ty : ty_float();
            else
                ret = ty_float();
            e->ty = ret;
            int rr = (ret->kind == TY_VOID) ? 0 : new_reg(ret);
            emit(OP_BUILTIN, ret->kind, bid, na ? args[0] : 0, e->u.call.n);
            for (int i = 1; i < na; i++)
                emit(OP_BUILTIN, ret->kind, bid, args[i], i + 1);
            return rr;
        }
        /* Typ-Konstruktor vec2/vec3/vec4/mat... */
        if (strncmp(e->u.call.name, "vec", 3) == 0 ||
            strncmp(e->u.call.name, "ivec", 4) == 0 ||
            strncmp(e->u.call.name, "uvec", 4) == 0 ||
            strncmp(e->u.call.name, "bvec", 4) == 0 ||
            strncmp(e->u.call.name, "mat", 3) == 0) {
            Type *cty = NULL;
            int n = e->u.call.n;
            if (strcmp(e->u.call.name,"vec2")==0) cty = ty_vector(TY_VEC2,2);
            else if (strcmp(e->u.call.name,"vec3")==0) cty = ty_vector(TY_VEC3,3);
            else if (strcmp(e->u.call.name,"vec4")==0) cty = ty_vector(TY_VEC4,4);
            else if (strcmp(e->u.call.name,"mat2")==0) cty = mk_type(TY_MAT2,0,NULL,-1);
            else if (strcmp(e->u.call.name,"mat3")==0) cty = mk_type(TY_MAT3,0,NULL,-1);
            else if (strcmp(e->u.call.name,"mat4")==0) cty = mk_type(TY_MAT4,0,NULL,-1);
            else cty = ty_float();
            (void)n;
            int first = 0;
            for (int i = 0; i < e->u.call.n; i++) {
                int a = gen_expr(e->u.call.args[i]);
                if (i == 0) first = a;
            }
            e->ty = cty;
            int rr = new_reg(cty);
            emit(OP_COPY, cty->kind, first, 0, 0);
            return rr;
        }
        /* Benutzerfunktion */
        FnDef *cfn = NULL;
        for (int i = 0; i < nfns; i++)
            if (strcmp(fns[i].name, e->u.call.name) == 0) { cfn = &fns[i]; break; }
        if (!cfn) error_at(e->line, "unbekannte Funktion '%s'", e->u.call.name);
        if (e->u.call.n != cfn->npar)
            error_at(e->line, "Aufruf '%s': %d Argumente, erwartet %d",
                     e->u.call.name, e->u.call.n, cfn->npar);
        int args[8];
        for (int i = 0; i < cfn->npar; i++) args[i] = gen_expr(e->u.call.args[i]);
        e->ty = cfn->ret;
        int rr = new_reg(cfn->ret);
        emit(OP_CALL, cfn->ret->kind, cfn - fns, args[0], cfn->npar);
        for (int i = 1; i < cfn->npar; i++)
            emit(OP_CALL, cfn->ret->kind, cfn - fns, args[i], i + 1);
        return rr;
    }
    case EX_MEMBER: {
        int o = gen_expr(e->u.mem.obj);
        Type *ot = e->u.mem.obj->ty;
        if (!ot || ot->kind != TY_STRUCT)
            error_at(e->line, "'.%s' nur auf struct-Typen", e->u.mem.field);
        StructDef *sd = &structs[ot->sid];
        int midx = -1;
        for (int i = 0; i < sd->nmem; i++)
            if (strcmp(sd->mname[i], e->u.mem.field) == 0) { midx = i; break; }
        if (midx < 0) error_at(e->line, "unbekanntes Member '%s.%s'", sd->name, e->u.mem.field);
        e->ty = sd->mtype[midx];
        int rr = new_reg(e->ty);
        emit(OP_MEMBER, e->ty->kind, o, midx, 0);
        return rr;
    }
    case EX_INDEX: {
        int o = gen_expr(e->u.idx.obj);
        int ix = gen_expr(e->u.idx.idx);
        Type *ot = e->u.idx.obj->ty;
        if (!ot || ot->kind != TY_ARRAY)
            error_at(e->line, "Indexoperator nur auf Arrays");
        e->ty = ot->base;
        int rr = new_reg(e->ty);
        emit(OP_INDEX, e->ty->kind, o, ix, 0);
        return rr;
    }
    case EX_SWIZZLE: {
        int o = gen_expr(e->u.swz.obj);
        Type *ot = e->u.swz.obj->ty;
        int lanes = (int)strlen(e->u.swz.sw);
        int base = (ot && ty_is_vector(ot->kind)) ? ot->kind : TY_VEC4;
        e->ty = ty_vector(base, lanes);
        int rr = new_reg(e->ty);
        int m = swizzle_mask(e->u.swz.sw);
        emit(OP_SWIZZLE, e->ty->kind, o, m & 0xFF, lanes);
        return rr;
    }
    }
    return 0;
}

static void gen_stmt(Stmt *s)
{
    switch (s->kind) {
    case ST_DECL: {
        Type *t = s->u.decl.ty;
        Sym *sym = sym_add(s->u.decl.name, t, S_LOCAL, cur_fn->nreg);
        if (s->u.decl.init) {
            int r = gen_expr(s->u.decl.init);
            emit(OP_STORE, t->kind, sym->slot, r, 0);
        } else {
            int r = new_reg(t);
            emit(OP_CONST_I, TY_INT, 0, 0, 0);
            emit(OP_STORE, t->kind, sym->slot, r, 0);
        }
        break;
    }
    case ST_EXPR:
        gen_expr(s->u.expr);
        break;
    case ST_RETURN:
        if (s->u.ret) {
            int r = gen_expr(s->u.ret);
            emit(OP_RETURN, cur_fn->ret->kind, r, 0, 0);
        } else {
            emit(OP_RETURN, TY_VOID, 0, 0, 0);
        }
        break;
    case ST_IF: {
        gen_expr(s->u.ifs.cond);
        gen_stmt(s->u.ifs.th);
        if (s->u.ifs.el) gen_stmt(s->u.ifs.el);
        break;
    }
    case ST_WHILE:
        gen_expr(s->u.wh.cond);
        gen_stmt(s->u.wh.body);
        break;
    case ST_FOR:
        if (s->u.forw.init) gen_stmt(s->u.forw.init);
        if (s->u.forw.cond) gen_expr(s->u.forw.cond);
        gen_stmt(s->u.forw.body);
        if (s->u.forw.inc) gen_expr(s->u.forw.inc);
        break;
    case ST_BLOCK:
        for (int i = 0; i < s->u.block.n; i++) gen_stmt(s->u.block.list[i]);
        break;
    case ST_BREAK:
    case ST_CONTINUE:
        break;
    }
}

static void gen_function(FnDef *f)
{
    cur_fn = f;
    f->nreg = 0;
    f->nins = 0;
    scope_push();
    for (int i = 0; i < f->npar; i++) {
        sym_add(f->pname[i], f->ptype[i], S_PARAM, f->nreg++);
    }
    gen_stmt(f->body);
    emit(OP_RETURN, f->ret->kind, 0, 0, 0);
    scope_pop();
    cur_fn = NULL;
}

/* ============================== Listing ============================== */

static const char *op_name(int op)
{
    static const char *names[] = {
        "nop","const.f","const.i","const.s","var","store","member","index",
        "swizzle","add","sub","mul","div","mod","neg","not","eq","ne","lt",
        "le","gt","ge","and","or","call","builtin","ret","copy"
    };
    return names[op];
}

static void print_listing(void)
{
    printf("==== gC-IR-Listing ======\n");
    printf("Typen: %d, Strukturen: %d, Globale: %d, Funktionen: %d, Pool-Eintraege: %d\n\n",
           ntypes, nstructs, nglobals, nfns, npool);

    printf("-- Konstanten-Pool --\n");
    for (int i = 0; i < npool; i++) {
        if (pool[i].tag == CP_F) printf("  f%d : float %.6f\n", i, pool[i].fval);
        else if (pool[i].tag == CP_I) printf("  i%d : int %d\n", i, pool[i].ival);
        else printf("  s%d : string \"%s\"\n", i, pool[i].sval);
    }

    printf("\n-- Struktur-Layout --\n");
    for (int i = 0; i < nstructs; i++) {
        StructDef *sd = &structs[i];
        printf("struct %s  (%d Bytes)\n", sd->name,
               sd->nmem ? sd->moff[sd->nmem - 1] + type_size(sd->mtype[sd->nmem - 1]) : 0);
        for (int m = 0; m < sd->nmem; m++)
            printf("  +%-3d %-10s %s\n", sd->moff[m], sd->mname[m], type_name(sd->mtype[m]));
    }

    printf("\n-- Globale --\n");
    for (int i = 0; i < nglobals; i++) {
        GlobalDef *g = &globals[i];
        printf("  g%-3d %-8s %-12s %s\n", g->slot, g->qualifier, type_name(g->ty), g->name);
    }

    printf("\n-- Funktionen --\n");
    for (int f = 0; f < nfns; f++) {
        FnDef *fn = &fns[f];
        printf("%s %s(", type_name(fn->ret), fn->name);
        for (int p = 0; p < fn->npar; p++) {
            if (p) printf(", ");
            printf("%s %s", type_name(fn->ptype[p]), fn->pname[p]);
        }
        printf(")  [%d Ins, %d Register]\n", fn->nins, fn->nreg);
        for (int i = 0; i < fn->nins; i++) {
            unsigned *ins = fn->ins[i];
            printf("  %03d: %-9s ty=%-3d a=%u b=%u c=%u\n",
                   i, op_name(ins[0]), ins[1], ins[2], ins[3], ins[4]);
        }
        printf("\n");
    }
}

/* ============================== Binaerformat (.gcb) ============================== */

static void put_u32(FILE *f, uint32_t v)
{
    fwrite(&v, 4, 1, f);
}
static void put_bytes(FILE *f, const void *p, size_t n) { fwrite(p, 1, n, f); }

static void emit_type(FILE *f, const Type *t)
{
    uint8_t kind = (uint8_t)t->kind;
    uint8_t count = (uint8_t)t->count;
    uint16_t sid = (uint16_t)(t->sid < 0 ? 0 : t->sid);
    put_bytes(f, &kind, 1);
    put_bytes(f, &count, 1);
    put_bytes(f, &sid, 2);
    if (t->kind == TY_ARRAY && t->base) emit_type(f, t->base);
}

static int write_binary(const char *path)
{
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "kann %s nicht schreiben: %s\n", path, strerror(errno)); return 1; }
    put_bytes(f, "GCB1", 4);
    put_u32(f, 1); /* Version */
    put_u32(f, (uint32_t)npool);
    for (int i = 0; i < npool; i++) {
        put_bytes(f, &pool[i].tag, 1);
        if (pool[i].tag == CP_F) put_bytes(f, &pool[i].fval, 4);
        else if (pool[i].tag == CP_I) put_bytes(f, &pool[i].ival, 4);
        else {
            uint16_t n = (uint16_t)strlen(pool[i].sval);
            put_bytes(f, &n, 2);
            put_bytes(f, pool[i].sval, n);
        }
    }
    put_u32(f, (uint32_t)nstructs);
    for (int i = 0; i < nstructs; i++) {
        StructDef *sd = &structs[i];
        char nm[32]; snprintf(nm, sizeof(nm), "%.31s", sd->name);
        put_bytes(f, nm, 32);
        put_u32(f, (uint32_t)sd->nmem);
        for (int m = 0; m < sd->nmem; m++) {
            char mn[32]; snprintf(mn, sizeof(mn), "%.31s", sd->mname[m]);
            put_bytes(f, mn, 32);
            emit_type(f, sd->mtype[m]);
            put_u32(f, (uint32_t)sd->moff[m]);
        }
    }
    put_u32(f, (uint32_t)nglobals);
    for (int i = 0; i < nglobals; i++) {
        GlobalDef *g = &globals[i];
        char nm[32]; snprintf(nm, sizeof(nm), "%.31s", g->name);
        put_bytes(f, nm, 32);
        emit_type(f, g->ty);
        put_u32(f, (uint32_t)g->slot);
    }
    put_u32(f, (uint32_t)nfns);
    for (int i = 0; i < nfns; i++) {
        FnDef *fn = &fns[i];
        char nm[32]; snprintf(nm, sizeof(nm), "%.31s", fn->name);
        put_bytes(f, nm, 32);
        emit_type(f, fn->ret);
        put_u32(f, (uint32_t)fn->npar);
        for (int p = 0; p < fn->npar; p++) emit_type(f, fn->ptype[p]);
        put_u32(f, (uint32_t)fn->nins);
        for (int k = 0; k < fn->nins; k++) {
            put_bytes(f, &fn->ins[k][0], 1);
            put_bytes(f, &fn->ins[k][1], 1);
            put_bytes(f, &fn->ins[k][2], 2);
            put_bytes(f, &fn->ins[k][3], 2);
            put_bytes(f, &fn->ins[k][4], 2);
        }
    }
    fclose(f);
    printf("Binaer geschrieben: %s\n", path);
    return 0;
}

/* ============================== Interpreter + 2D-Host ============================== */

/* Eigene Mathematik ohne libm (Host-Renderer). */
static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float h_sqrt(float x)
{
    if (x <= 0.0f) return 0.0f;
    float r = x;
    for (int k = 0; k < 16; k++) r = 0.5f * (r + x / r);
    return r;
}

static float h_sin(float x)
{
    const float P = 3.14159265358979f, P2 = 6.28318530717959f, H = 1.57079632679490f;
    while (x >  H) x -= P2;
    while (x < -H) x += P2;
    int neg = 0;
    if (x < 0.0f) { x = -x; neg = 1; }
    if (x > H) x = P - x;
    float x2 = x * x;
    float s = x * (1.0f - x2 * (1.0f / 6.0f)
                   + x2 * x2 * (1.0f / 120.0f)
                   - x2 * x2 * x2 * (1.0f / 5040.0f));
    return neg ? -s : s;
}

static float h_cos(float x) { return h_sin(1.57079632679490f - x); }

static float fmin2(float a, float b) { return a < b ? a : b; }
static float fmax2(float a, float b) { return a > b ? a : b; }

/* ---------- Werte ---------- */

enum { V_NONE = 0, V_F, V_I, V_U, V_B, V_V2, V_V3, V_V4, V_STR, V_REF, V_BMP };

typedef struct {
    int kind;
    float f[4];
    int ref;
} Val;

static Val v_float(float x)
{
    Val v; memset(&v, 0, sizeof(v)); v.kind = V_F; v.f[0] = x; return v;
}
static Val v_int(int x)
{
    Val v; memset(&v, 0, sizeof(v)); v.kind = V_I; v.f[0] = (float)x; return v;
}
static Val v_bool(int b)
{
    Val v; memset(&v, 0, sizeof(v)); v.kind = V_B; v.f[0] = b ? 1.0f : 0.0f; return v;
}
static Val v_vec(int n, float a, float b, float c, float d)
{
    Val v; memset(&v, 0, sizeof(v));
    v.kind = n == 2 ? V_V2 : n == 3 ? V_V3 : V_V4;
    v.f[0] = a; v.f[1] = b; v.f[2] = c; v.f[3] = d;
    return v;
}
static Val v_str(int pool_idx)
{
    Val v; memset(&v, 0, sizeof(v)); v.kind = V_STR; v.ref = pool_idx; return v;
}

static int v_lanes(Val v)
{
    if (v.kind == V_V2) return 2;
    if (v.kind == V_V3) return 3;
    if (v.kind == V_V4) return 4;
    return 1;
}
static int v_truth(Val v) { return v.f[0] != 0.0f; }

/* ---------- Speicher fuer Structs/Arrays ---------- */

static float gmem[16384];
static int gmem_used;

static int mem_alloc(int nfloats)
{
    int a = gmem_used;
    gmem_used += nfloats;
    if (gmem_used > 16384) error_at(0, "Speicher fuer Struct/Array voll");
    return a;
}

static int type_floats(Type *t)
{
    if (!t) return 0;
    switch (t->kind) {
    case TY_BOOL: case TY_INT: case TY_UINT: case TY_FLOAT:
    case TY_STRING: case TY_SAMPLER2D:
        return 1;
    case TY_BVEC2: case TY_IVEC2: case TY_UVEC2: case TY_VEC2: return 2;
    case TY_BVEC3: case TY_IVEC3: case TY_UVEC3: case TY_VEC3: return 3;
    case TY_BVEC4: case TY_IVEC4: case TY_UVEC4: case TY_VEC4: return 4;
    case TY_MAT2: return 4;
    case TY_MAT3: return 9;
    case TY_MAT4: return 16;
    case TY_ARRAY: return t->count * type_floats(t->base);
    case TY_STRUCT: {
        StructDef *sd = &structs[t->sid];
        int n = 0;
        for (int m = 0; m < sd->nmem; m++) n += type_floats(sd->mtype[m]);
        return n;
    }
    default: return 1;
    }
}

static Val gvals[256];

static void host_reset_globals(void)
{
    gmem_used = 0;
    for (int i = 0; i < nglobals; i++) {
        GlobalDef *g = &globals[i];
        Val v; memset(&v, 0, sizeof(v));
        Type *t = g->ty;
        if (t->kind == TY_ARRAY || t->kind == TY_STRUCT) {
            v.kind = V_REF;
            v.ref = mem_alloc(type_floats(t));
        } else if (t->kind == TY_STRING) {
            v.kind = V_STR;
            v.ref = (g->pool >= 0 ? g->pool : 0);
        } else if (t->kind == TY_VEC2) {
            v.kind = V_V2;
        } else if (t->kind == TY_VEC3) {
            v.kind = V_V3;
        } else if (t->kind == TY_VEC4) {
            v.kind = V_V4;
        } else {
            v.kind = V_F;
        }
        gvals[i] = v;
    }
}

/* ---------- Bitmap-Puffer ---------- */

typedef struct { int w, h, persist; uint32_t *px; } Bmp;
static Bmp bmaps[16];
static int nbm;

/* ---------- Text-Operationen (Zeichnung durch den X11-Host) ---------- */

typedef struct {
    float x, y, size;
    float cr, cg, cb, ca;
    char font[64];
    char text[128];
} TextOp;
static TextOp texts[256];
static int ntext;

/* ---------- Framebuffer ---------- */

static uint32_t *g_fb;
static int g_fbw, g_fbh;

static uint32_t pack_color(Val c)
{
    int r = (int)(c.f[0] * 255.0f + 0.5f);
    int g = (int)(c.f[1] * 255.0f + 0.5f);
    int b = (int)(c.f[2] * 255.0f + 0.5f);
    if (r < 0) { r = 0; }
    if (r > 255) { r = 255; }
    if (g < 0) { g = 0; }
    if (g > 255) { g = 255; }
    if (b < 0) { b = 0; }
    if (b > 255) { b = 255; }
    return (uint32_t)((r << 16) | (g << 8) | b);
}

static void fb_pixel(int x, int y, Val c)
{
    if (x < 0 || y < 0 || x >= g_fbw || y >= g_fbh) return;
    g_fb[y * g_fbw + x] = pack_color(c);
}

/* Alpha-Blend eines Glyphen-Pixels in den Framebuffer (GPU-Puffer) */
static void fb_blend(int x, int y, Val c, float a)
{
    if (x < 0 || y < 0 || x >= g_fbw || y >= g_fbh) return;
    if (a <= 0.0f) return;
    if (a > 1.0f) a = 1.0f;
    uint32_t d = g_fb[y * g_fbw + x];
    float ia = 1.0f - a;
    int r = (int)(((d >> 16) & 255) * ia + c.f[0] * 255.0f * a);
    int g = (int)(((d >> 8) & 255) * ia + c.f[1] * 255.0f * a);
    int b = (int)((d & 255) * ia + c.f[2] * 255.0f * a);
    if (r > 255) r = 255;
    if (g > 255) g = 255;
    if (b > 255) b = 255;
    g_fb[y * g_fbw + x] = (uint32_t)((r << 16) | (g << 8) | b);
}

static void shape_pixel(float x, float y, Val c);
static void fb_clear(Val c)
{
    uint32_t p = pack_color(c);
    for (int i = 0; i < g_fbw * g_fbh; i++) g_fb[i] = p;
}

static void fb_line_thick(float x1f, float y1f, float x2f, float y2f,
                          Val c, float thick)
{
    int x0 = (int)x1f, y0 = (int)y1f;
    int x1 = (int)x2f, y1 = (int)y2f;
    int dx = abs(x1 - x0), dy = -abs(y1 - y0);
    int sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    int half = (int)(thick * 0.5f);
    for (;;) {
        for (int oy = -half; oy <= half; oy++)
            for (int ox = -half; ox <= half; ox++)
                shape_pixel((float)x0 + ox, (float)y0 + oy, c);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

static void fb_line(float x1f, float y1f, float x2f, float y2f,
                    Val c, float osize, Val oc)
{
    if (osize > 0.0f)
        fb_line_thick(x1f, y1f, x2f, y2f, oc, osize);
    int x0 = (int)x1f, y0 = (int)y1f;
    int x1 = (int)x2f, y1 = (int)y2f;
    int dx = abs(x1 - x0), dy = -abs(y1 - y0);
    int sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    for (;;) {
        shape_pixel((float)x0, (float)y0, c);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

static void fb_rect_fill(float xf, float yf, float wf, float hf, Val c)
{
    int x0 = (int)xf, y0 = (int)yf;
    int w = (int)wf, h = (int)hf;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            shape_pixel((float)(x0 + x), (float)(y0 + y), c);
}

static void fb_rect(float xf, float yf, float wf, float hf,
                    Val c, float osize, Val oc)
{
    if (osize > 0.0f) {
        int o = (int)osize;
        fb_rect_fill(xf, yf, wf, hf, oc);
        if (o > 0 && wf > 2.0f * o && hf > 2.0f * o)
            fb_rect_fill(xf + (float)o, yf + (float)o,
                         wf - 2.0f * o, hf - 2.0f * o, c);
        return;
    }
    fb_rect_fill(xf, yf, wf, hf, c);
}

static void fb_circle_fill(float cx, float cy, float r, Val c)
{
    int ir = (int)r;
    for (int y = -ir; y <= ir; y++) {
        float dy = (float)y;
        float span = h_sqrt(r * r - dy * dy);
        int x0 = (int)(cx - span);
        int x1 = (int)(cx + span);
        int yy = (int)cy + y;
        for (int x = x0; x <= x1; x++) shape_pixel((float)x, (float)yy, c);
    }
}

static void fb_circle(float cx, float cy, float r,
                      Val c, float osize, Val oc)
{
    if (osize > 0.0f) {
        fb_circle_fill(cx, cy, r, oc);
        float ri = r - osize;
        if (ri > 0.0f) fb_circle_fill(cx, cy, ri, c);
        return;
    }
    fb_circle_fill(cx, cy, r, c);
}

static float edge_fn(float ax, float ay, float bx, float by,
                      float px, float py)
{
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

static void fb_triangle(Val a, Val b, Val c, Val col,
                        float osize, Val oc)
{
    float ax = a.f[0], ay = a.f[1];
    float bx = b.f[0], by = b.f[1];
    float cx = c.f[0], cy = c.f[1];
    if (osize > 0.0f) {
        fb_line_thick(ax, ay, bx, by, oc, osize);
        fb_line_thick(bx, by, cx, cy, oc, osize);
        fb_line_thick(cx, cy, ax, ay, oc, osize);
    }
    int x0 = (int)fmin2(ax, fmin2(bx, cx));
    int x1 = (int)fmax2(ax, fmax2(bx, cx));
    int y0 = (int)fmin2(ay, fmin2(by, cy));
    int y1 = (int)fmax2(ay, fmax2(by, cy));
    for (int y = y0; y <= y1; y++) {
        for (int x = x0; x <= x1; x++) {
            float e1 = edge_fn(ax, ay, bx, by, (float)x, (float)y);
            float e2 = edge_fn(bx, by, cx, cy, (float)x, (float)y);
            float e3 = edge_fn(cx, cy, ax, ay, (float)x, (float)y);
            int ok = (e1 >= 0 && e2 >= 0 && e3 >= 0) ||
                     (e1 <= 0 && e2 <= 0 && e3 <= 0);
            if (ok) shape_pixel(x, y, col);
        }
    }
}

/* ---------- Stiftzustand: Farbe, Dicke, Kamera, Zoom-Ansicht ---------- */

static Val pen_color;
static float brush_size = 1.0f;
static Val cam_pos;
static float view_zoom = 1.0f;
static float view_ox = 0.0f;
static float view_oy = 0.0f;

/* Eingabezustand des X11-Hosts (Mausposition, Rad, Zeit fuer Video) */
static float g_mx = 0.0f;
static float g_my = 0.0f;
static float g_wheel = 0.0f;
static float g_host_time = 0.0f;

static float tx_x(float x) { return x * view_zoom + view_ox; }
static float tx_y(float y) { return y * view_zoom + view_oy; }

static void shape_pixel(float x, float y, Val c)
{
    int px = (int)tx_x(x);
    int py = (int)tx_y(y);
    int half = (int)(brush_size * 0.5f);
    for (int dy = -half; dy <= half; dy++)
        for (int dx = -half; dx <= half; dx++)
            fb_pixel(px + dx, py + dy, c);
}

/* ---------- Filter-Puffer ---------- */

static uint32_t *tmp_fb = NULL;
static int tmp_w = 0, tmp_h = 0;
static uint32_t *prev_fb = NULL;
static int prev_w = 0, prev_h = 0;

static uint32_t *fb_ensure(uint32_t **slot, int *sw, int *sh)
{
    if (*slot && *sw == g_fbw && *sh == g_fbh) return *slot;
    free(*slot);
    *slot = calloc((size_t)g_fbw * (size_t)g_fbh, sizeof(uint32_t));
    *sw = g_fbw;
    *sh = g_fbh;
    return *slot;
}

static int lum(uint32_t p)
{
    int r = (int)((p >> 16) & 255);
    int g = (int)((p >> 8) & 255);
    int b = (int)(p & 255);
    return (r * 77 + g * 150 + b * 29) >> 8;
}
static uint32_t gray(int v)
{
    if (v < 0) v = 0;
    if (v > 255) v = 255;
    return (uint32_t)((v << 16) | (v << 8) | v);
}

/* Sobel-Kantenfilter (3x3, Gx/Gy) */
static void f_sobel(void)
{
    uint32_t *t = fb_ensure(&tmp_fb, &tmp_w, &tmp_h);
    int w = g_fbw, h = g_fbh;
    for (int y = 1; y < h - 1; y++) {
        for (int x = 1; x < w - 1; x++) {
            int gx = 0, gy = 0;
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    int l = lum(g_fb[(y + j) * w + (x + i)]);
                    gx += l * (i == -1 ? -1 : i == 1 ? 1 : 0) *
                          (j == 0 ? 2 : 1);
                    gy += l * (j == -1 ? -1 : j == 1 ? 1 : 0) *
                          (i == 0 ? 2 : 1);
                }
            }
            t[y * w + x] = gray((int)h_sqrt((float)(gx * gx + gy * gy)));
        }
    }
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            if (y == 0 || y == h - 1 || x == 0 || x == w - 1)
                t[y * w + x] = g_fb[y * w + x];
    memcpy(g_fb, t, (size_t)w * (size_t)h * sizeof(uint32_t));
}

/* Gauss-Blur (3x3, 1-2-1 / 2-4-2 / 1-2-1, /16) */
static void f_gauss(void)
{
    uint32_t *t = fb_ensure(&tmp_fb, &tmp_w, &tmp_h);
    static const int k[3][3] = {
        { 1, 2, 1 }, { 2, 4, 2 }, { 1, 2, 1 }
    };
    int w = g_fbw, h = g_fbh;
    for (int y = 1; y < h - 1; y++) {
        for (int x = 1; x < w - 1; x++) {
            int sr = 0, sg = 0, sb = 0;
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    uint32_t p = g_fb[(y + j) * w + (x + i)];
                    int wt = k[j + 1][i + 1];
                    sr += (int)((p >> 16) & 255) * wt;
                    sg += (int)((p >> 8) & 255) * wt;
                    sb += (int)(p & 255) * wt;
                }
            }
            t[y * w + x] = (uint32_t)(((sr / 16) << 16) |
                                      ((sg / 16) << 8) | (sb / 16));
        }
    }
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            if (y == 0 || y == h - 1 || x == 0 || x == w - 1)
                t[y * w + x] = g_fb[y * w + x];
    memcpy(g_fb, t, (size_t)w * (size_t)h * sizeof(uint32_t));
}

/* Hadamard-/Walsh-Filter: 2x2 Hochpass (a+d)-(b+c) */
static void f_hadamard(void)
{
    int w = g_fbw, h = g_fbh;
    for (int y = 0; y < h - 1; y += 1) {
        for (int x = 0; x < w - 1; x += 1) {
            int la = lum(g_fb[y * w + x]);
            int lb = lum(g_fb[y * w + x + 1]);
            int lc = lum(g_fb[(y + 1) * w + x]);
            int ld = lum(g_fb[(y + 1) * w + x + 1]);
            int v = (la + ld) - (lb + lc);
            uint32_t g = gray(v < 0 ? -v : v);
            g_fb[y * w + x] = g;
            g_fb[y * w + x + 1] = g;
            g_fb[(y + 1) * w + x] = g;
            g_fb[(y + 1) * w + x + 1] = g;
        }
    }
}

/* Gespenster-/Nachziehfilter: Current mit Vorframe mischen (Persistence) */
static void f_ghost(float alpha)
{
    uint32_t *p = fb_ensure(&prev_fb, &prev_w, &prev_h);
    int w = g_fbw, h = g_fbh;
    if (alpha < 0.0f) alpha = 0.0f;
    if (alpha > 1.0f) alpha = 1.0f;
    float ia = 1.0f - alpha;
    for (int i = 0; i < w * h; i++) {
        uint32_t cur = g_fb[i];
        uint32_t old = p[i];
        int cr = (int)(((cur >> 16) & 255) * alpha + ((old >> 16) & 255) * ia);
        int cg = (int)(((cur >> 8) & 255) * alpha + ((old >> 8) & 255) * ia);
        int cb = (int)((cur & 255) * alpha + (old & 255) * ia);
        g_fb[i] = (uint32_t)((cr << 16) | (cg << 8) | cb);
        p[i] = cur;
    }
}

/* HSV(A)->RGBA ohne libm: sektorweise Linearmischung, h in [0,1) */
static Val f_hsva(float h, float s, float v, float a)
{
    while (h < 0.0f) h += 1.0f;
    while (h >= 1.0f) h -= 1.0f;
    if (s < 0.0f) s = 0.0f; else if (s > 1.0f) s = 1.0f;
    if (v < 0.0f) v = 0.0f; else if (v > 1.0f) v = 1.0f;
    int k = (int)(h * 6.0f);
    if (k < 0) k = 0; else if (k > 5) k = 5;
    float f = h * 6.0f - (float)k;
    float p = v * (1.0f - s);
    float q = v * (1.0f - f * s);
    float t = v * (1.0f - (1.0f - f) * s);
    float r, g, b;
    switch (k) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    default: r = v; g = p; b = q; break;
    }
    return v_vec(4, r, g, b, a);
}

/* Video-Quelle: persistenter animierter Bitmap-Slot (0..15) */
#define VID_W 48
#define VID_H 48
static Val f_video(int slot)
{
    if (slot < 0) slot = 0;
    if (slot >= 16) slot = 15;
    Bmp *b = &bmaps[slot];
    if (!b->px) {
        b->w = VID_W;
        b->h = VID_H;
        b->persist = 1;
        b->px = calloc((size_t)b->w * (size_t)b->h, sizeof(uint32_t));
    }
    if (nbm <= slot) nbm = slot + 1;
    for (int y = 0; y < b->h; y++) {
        for (int x = 0; x < b->w; x++) {
            float hue = g_host_time * 0.22f +
                        (float)(x + y) / (float)(b->w + b->h);
            Val c = f_hsva(hue, 0.85f, 0.95f, 1.0f);
            b->px[y * b->w + x] = pack_color(c);
        }
    }
    Val v;
    memset(&v, 0, sizeof(v));
    v.kind = V_BMP;
    v.ref = slot;
    return v;
}

/* ---------- Interpreter-Scope ---------- */

typedef struct ISym {
    char name[MAX_ID];
    Val val;
    struct ISym *next;
} ISym;

typedef struct IScope {
    ISym *head;
    struct IScope *parent;
} IScope;

static IScope *is_scope;

static void is_push(void)
{
    IScope *s = calloc(1, sizeof(IScope));
    s->parent = is_scope;
    is_scope = s;
}
static void is_pop(void)
{
    IScope *s = is_scope;
    is_scope = s->parent;
    free(s);
}
static ISym *is_add(const char *name, Val v)
{
    ISym *s = calloc(1, sizeof(ISym));
    snprintf(s->name, sizeof(s->name), "%.63s", name);
    s->val = v;
    s->next = is_scope ? is_scope->head : NULL;
    if (is_scope) is_scope->head = s;
    return s;
}
static ISym *is_find(const char *name)
{
    for (IScope *s = is_scope; s; s = s->parent)
        for (ISym *p = s->head; p; p = p->next)
            if (strcmp(p->name, name) == 0) return p;
    return NULL;
}

enum { EX_OK = 0, EX_RET, EX_BRK, EX_CONT };

static Val ret_val;
static int ret_flag;

static Val exec_expr(Expr *e);
static int exec_stmt(Stmt *s);
static Val call_user(FnDef *fn, Val *args, int n);

/* ---------- Ausdrucksauswertung ---------- */

static Val exec_bin(int op, Val l, Val r)
{
    int cmp = (op == T_EQ || op == T_NE || op == T_LT || op == T_LE ||
               op == T_GT || op == T_GE);
    if (cmp) {
        float lv = l.f[0], rv = r.f[0];
        int z = 0;
        switch (op) {
        case T_EQ: z = lv == rv; break;
        case T_NE: z = lv != rv; break;
        case T_LT: z = lv < rv;  break;
        case T_LE: z = lv <= rv; break;
        case T_GT: z = lv > rv;  break;
        case T_GE: z = lv >= rv; break;
        }
        return v_bool(z);
    }
    int ln = v_lanes(l), rn = v_lanes(r), n = ln > rn ? ln : rn;
    Val out; memset(&out, 0, sizeof(out));
    out.kind = n == 1 ? V_F : n == 2 ? V_V2 : n == 3 ? V_V3 : V_V4;
    for (int i = 0; i < n; i++) {
        float lv = i < ln ? l.f[i] : l.f[0];
        float rv = i < rn ? r.f[i] : r.f[0];
        switch (op) {
        case T_PLUS:  out.f[i] = lv + rv; break;
        case T_MINUS: out.f[i] = lv - rv; break;
        case T_STAR:  out.f[i] = lv * rv; break;
        case T_SLASH: out.f[i] = rv != 0.0f ? lv / rv : 0.0f; break;
        case T_PERCENT: out.f[i] = (float)((int)lv % (int)rv); break;
        case T_AND:   out.f[i] = (lv != 0.0f && rv != 0.0f) ? 1.0f : 0.0f; break;
        case T_OR:    out.f[i] = (lv != 0.0f || rv != 0.0f) ? 1.0f : 0.0f; break;
        default:      out.f[i] = lv; break;
        }
    }
    return out;
}

static void store_lvalue(Expr *l, Val v)
{
    if (l->kind == EX_VAR) {
        ISym *s = is_find(l->u.name);
        if (s) { s->val = v; return; }
        GlobalDef *g = global_find(l->u.name);
        if (g) { gvals[g->slot] = v; return; }
        error_at(l->line, "unbekannte Variable '%s'", l->u.name);
        return;
    }
    if (l->kind == EX_MEMBER) {
        Val o = exec_expr(l->u.mem.obj);
        Type *ot = l->u.mem.obj->ty;
        StructDef *sd = &structs[ot->sid];
        int midx = -1;
        for (int m = 0; m < sd->nmem; m++)
            if (strcmp(sd->mname[m], l->u.mem.field) == 0) { midx = m; break; }
        if (midx < 0) error_at(l->line, "unbekanntes Member '%s'", l->u.mem.field);
        int base = o.ref + sd->moff[midx] / 4;
        int nf = type_floats(sd->mtype[midx]);
        for (int k = 0; k < nf; k++) gmem[base + k] = v.f[k];
        return;
    }
    if (l->kind == EX_INDEX) {
        Val o = exec_expr(l->u.idx.obj);
        Val ix = exec_expr(l->u.idx.idx);
        int elem = v_lanes(v);
        if (elem <= 1) {
            Type *ot = l->u.idx.obj->ty;
            if (!ot && l->u.idx.obj->kind == EX_VAR) {
                GlobalDef *g = global_find(l->u.idx.obj->u.name);
                if (g) ot = g->ty;
            }
            if (ot && ot->kind == TY_ARRAY) elem = type_floats(ot->base);
        }
        int base = o.ref + (int)ix.f[0] * elem;
        for (int k = 0; k < elem; k++) gmem[base + k] = v.f[k];
        return;
    }
    error_at(l->line, "Zuweisung hier nicht unterstuetzt");
}

static Val call_builtin(int bid, Val *a, int n);

static Val exec_expr(Expr *e)
{
    switch (e->kind) {
    case EX_NUM_F: return v_float(e->u.fv);
    case EX_NUM_I: return v_int(e->u.iv);
    case EX_NUM_S: return v_str(e->u.sid);
    case EX_VAR: {
        ISym *s = is_find(e->u.name);
        if (s) return s->val;
        GlobalDef *g = global_find(e->u.name);
        if (g) return gvals[g->slot];
        error_at(e->line, "unbekannte Variable '%s'", e->u.name);
        return v_float(0.0f);
    }
    case EX_BIN: {
        if (e->u.bin.op == T_QUEST) {
            Val cond = exec_expr(e->u.bin.l);
            Val th = exec_expr(e->u.bin.r->u.bin.l);
            Val el = exec_expr(e->u.bin.r->u.bin.r);
            return v_truth(cond) ? th : el;
        }
        Val l = exec_expr(e->u.bin.l);
        Val r = exec_expr(e->u.bin.r);
        return exec_bin(e->u.bin.op, l, r);
    }
    case EX_ASSIGN: {
        Val r = exec_expr(e->u.bin.r);
        store_lvalue(e->u.bin.l, r);
        return r;
    }
    case EX_UN: {
        Val v = exec_expr(e->u.un.e);
        if (e->u.un.op == T_MINUS) {
            for (int i = 0; i < 4; i++) v.f[i] = -v.f[i];
            return v;
        }
        if (e->u.un.op == T_BANG) return v_bool(!v_truth(v));
        return v;
    }
    case EX_CALL: {
        int bid = builtin_id(e->u.call.name);
        Val args[8];
        int na = e->u.call.n < 8 ? e->u.call.n : 8;
        for (int i = 0; i < na; i++) args[i] = exec_expr(e->u.call.args[i]);
        if (bid >= 0) return call_builtin(bid, args, na);

        if (strcmp(e->u.call.name, "vec2") == 0)
            return v_vec(2, na > 0 ? args[0].f[0] : 0.0f,
                             na > 1 ? args[1].f[0] : 0.0f, 0.0f, 0.0f);
        if (strcmp(e->u.call.name, "vec3") == 0)
            return v_vec(3, na > 0 ? args[0].f[0] : 0.0f,
                             na > 1 ? args[1].f[0] : 0.0f,
                             na > 2 ? args[2].f[0] : 0.0f, 0.0f);
        if (strcmp(e->u.call.name, "vec4") == 0)
            return v_vec(4, na > 0 ? args[0].f[0] : 0.0f,
                             na > 1 ? args[1].f[0] : 0.0f,
                             na > 2 ? args[2].f[0] : 0.0f,
                             na > 3 ? args[3].f[0] : 1.0f);
        if (!strncmp(e->u.call.name, "mat", 3)) return v_float(0.0f);

        FnDef *cfn = NULL;
        for (int i = 0; i < nfns; i++)
            if (strcmp(fns[i].name, e->u.call.name) == 0) { cfn = &fns[i]; break; }
        if (!cfn) error_at(e->line, "unbekannte Funktion '%s'", e->u.call.name);
        return call_user(cfn, args, na);
    }
    case EX_MEMBER: {
        Val o = exec_expr(e->u.mem.obj);
        Type *ot = e->u.mem.obj->ty;
        StructDef *sd = &structs[ot->sid];
        int midx = -1;
        for (int m = 0; m < sd->nmem; m++)
            if (strcmp(sd->mname[m], e->u.mem.field) == 0) { midx = m; break; }
        if (midx < 0) error_at(e->line, "unbekanntes Member '%s'", e->u.mem.field);
        int base = o.ref + sd->moff[midx] / 4;
        int nf = type_floats(sd->mtype[midx]);
        Val r; memset(&r, 0, sizeof(r));
        r.kind = nf == 2 ? V_V2 : nf == 3 ? V_V3 : nf == 4 ? V_V4 : V_F;
        for (int k = 0; k < nf; k++) r.f[k] = gmem[base + k];
        return r;
    }
    case EX_INDEX: {
        Val o = exec_expr(e->u.idx.obj);
        Val ix = exec_expr(e->u.idx.idx);
        Type *ot = e->u.idx.obj->ty;
        if (!ot && e->u.idx.obj->kind == EX_VAR) {
            GlobalDef *g = global_find(e->u.idx.obj->u.name);
            if (g) ot = g->ty;
        }
        int elem = (ot && ot->kind == TY_ARRAY) ? type_floats(ot->base)
                                                : v_lanes(o);
        int base = o.ref + (int)ix.f[0] * elem;
        Val r; memset(&r, 0, sizeof(r));
        r.kind = elem == 2 ? V_V2 : elem == 3 ? V_V3 : elem == 4 ? V_V4 : V_F;
        for (int k = 0; k < elem; k++) r.f[k] = gmem[base + k];
        return r;
    }
    case EX_SWIZZLE: {
        Val o = exec_expr(e->u.swz.obj);
        int m = swizzle_mask(e->u.swz.sw);
        int lanes = (int)strlen(e->u.swz.sw);
        Val r; memset(&r, 0, sizeof(r));
        r.kind = lanes == 2 ? V_V2 : lanes == 3 ? V_V3 : V_V4;
        for (int i = lanes - 1; i >= 0; i--) {
            int bit = m & 3; m >>= 2;
            r.f[i] = o.f[bit];
        }
        return r;
    }
    }
    return v_float(0.0f);
}

/* ---------- Anweisungen ---------- */

static Val call_user(FnDef *fn, Val *args, int n)
{
    IScope *save = is_scope;
    is_push();
    for (int i = 0; i < n && i < fn->npar; i++)
        is_add(fn->pname[i], args[i]);
    ret_flag = 0;
    exec_stmt(fn->body);
    is_pop();
    is_scope = save;
    Val r = ret_flag ? ret_val : v_float(0.0f);
    ret_flag = 0;
    return r;
}

static int exec_stmt(Stmt *s)
{
    switch (s->kind) {
    case ST_DECL: {
        Val v; memset(&v, 0, sizeof(v));
        Type *t = s->u.decl.ty;
        if (t->kind == TY_ARRAY || t->kind == TY_STRUCT) {
            v.kind = V_REF;
            v.ref = mem_alloc(type_floats(t));
        } else {
            v.kind = V_F;
        }
        if (s->u.decl.init) v = exec_expr(s->u.decl.init);
        is_add(s->u.decl.name, v);
        return EX_OK;
    }
    case ST_EXPR:
        (void)exec_expr(s->u.expr);
        return EX_OK;
    case ST_RETURN:
        ret_flag = 1;
        ret_val = s->u.ret ? exec_expr(s->u.ret) : v_float(0.0f);
        return EX_RET;
    case ST_IF: {
        Val c = exec_expr(s->u.ifs.cond);
        if (v_truth(c)) return exec_stmt(s->u.ifs.th);
        if (s->u.ifs.el) return exec_stmt(s->u.ifs.el);
        return EX_OK;
    }
    case ST_WHILE:
        for (;;) {
            Val c = exec_expr(s->u.wh.cond);
            if (!v_truth(c)) break;
            int st = exec_stmt(s->u.wh.body);
            if (st == EX_BRK) break;
            if (st == EX_CONT) continue;
        }
        return EX_OK;
    case ST_FOR:
        if (s->u.forw.init) exec_stmt(s->u.forw.init);
        for (;;) {
            if (s->u.forw.cond) {
                Val c = exec_expr(s->u.forw.cond);
                if (!v_truth(c)) break;
            }
            int st = exec_stmt(s->u.forw.body);
            if (st == EX_BRK) break;
            if (s->u.forw.inc) (void)exec_expr(s->u.forw.inc);
            if (st == EX_CONT) continue;
        }
        return EX_OK;
    case ST_BLOCK: {
        is_push();
        int st = EX_OK;
        for (int i = 0; i < s->u.block.n; i++) {
            st = exec_stmt(s->u.block.list[i]);
            if (st != EX_OK) break;
        }
        is_pop();
        return st;
    }
    case ST_BREAK:  return EX_BRK;
    case ST_CONTINUE: return EX_CONT;
    }
    return EX_OK;
}

/* ---------- Builtins ---------- */

static Val call_builtin(int bid, Val *a, int n)
{
    (void)n;
    switch (bid) {
    case 0: { /* dot */
        Val l = a[0], r = a[1];
        float s = 0.0f;
        int k = v_lanes(l);
        for (int i = 0; i < k; i++) s += l.f[i] * r.f[i];
        return v_float(s);
    }
    case 1: { /* cross (vec3) */
        Val l = a[0], r = a[1];
        return v_vec(3,
            l.f[1] * r.f[2] - l.f[2] * r.f[1],
            l.f[2] * r.f[0] - l.f[0] * r.f[2],
            l.f[0] * r.f[1] - l.f[1] * r.f[0], 0.0f);
    }
    case 2: { /* length */
        Val v = a[0];
        float s = 0.0f;
        int k = v_lanes(v);
        for (int i = 0; i < k; i++) s += v.f[i] * v.f[i];
        return v_float(h_sqrt(s));
    }
    case 3: { /* normalize */
        Val v = a[0];
        float s = 0.0f;
        int k = v_lanes(v);
        for (int i = 0; i < k; i++) s += v.f[i] * v.f[i];
        float len = h_sqrt(s);
        if (len == 0.0f) return v;
        for (int i = 0; i < k; i++) v.f[i] /= len;
        return v;
    }
    case 4: { /* mix(a,b,k) */
        Val l = a[0], r = a[1], kk = a[2];
        Val o;
        memset(&o, 0, sizeof(o));
        o.kind = l.kind;
        int m = v_lanes(l);
        for (int i = 0; i < m; i++)
            o.f[i] = l.f[i] + (r.f[i] - l.f[i]) * kk.f[0];
        return o;
    }
    case 5: { /* clamp(x,lo,hi) */
        Val v = a[0];
        for (int i = 0; i < 4; i++) {
            if (v.f[i] < a[1].f[0]) v.f[i] = a[1].f[0];
            if (v.f[i] > a[2].f[0]) v.f[i] = a[2].f[0];
        }
        return v;
    }
    case 6: { /* smoothstep(e0,e1,x) */
        float t = (a[2].f[0] - a[0].f[0]) / (a[1].f[0] - a[0].f[0]);
        if (t < 0.0f) { t = 0.0f; }
        if (t > 1.0f) { t = 1.0f; }
        return v_float(t * t * (3.0f - 2.0f * t));
    }
    case 7: { /* fract */
        Val v = a[0];
        for (int i = 0; i < 4; i++) v.f[i] -= (float)(int)v.f[i];
        return v;
    }
    case 8: { /* min */
        Val l = a[0], r = a[1];
        for (int i = 0; i < 4; i++) {
            if (r.f[i] < l.f[i]) l.f[i] = r.f[i];
        }
        return l;
    }
    case 9: { /* max */
        Val l = a[0], r = a[1];
        for (int i = 0; i < 4; i++) {
            if (r.f[i] > l.f[i]) l.f[i] = r.f[i];
        }
        return l;
    }
    case 10: { /* abs */
        Val v = a[0];
        for (int i = 0; i < 4; i++) {
            if (v.f[i] < 0.0f) v.f[i] = -v.f[i];
        }
        return v;
    }
    case 11: { /* sin */
        Val v = a[0];
        for (int i = 0; i < 4; i++) v.f[i] = h_sin(v.f[i]);
        return v;
    }
    case 12: { /* cos */
        Val v = a[0];
        for (int i = 0; i < 4; i++) v.f[i] = h_cos(v.f[i]);
        return v;
    }
    case 13: /* texture(sampler,uv) -> Platzhalter vec4(0,0,0,1) */
        return v_vec(4, 0.0f, 0.0f, 0.0f, 1.0f);
    case 14: { /* note(string) */
        static int once = 0;
        if (!once) {
            once = 1;
            if (a[0].kind == V_STR)
                printf("[note] %s\n", pool[a[0].ref].sval);
        }
        return v_float(0.0f);
    }
    /* ----- 2D-Shapes ----- */
    case 15: { fb_clear(a[0]); return v_float(0.0f); } /* fill(color) */
    case 16: {
        Val k = v_vec(4, 0.0f, 0.0f, 0.0f, 1.0f);
        fb_clear(k);
        return v_float(0.0f);
    }
    case 17:
    case 18: {
        Val c = n >= 3 ? a[2] : pen_color;
        shape_pixel(a[0].f[0], a[1].f[0], c);
        return v_float(0.0f);
    }
    case 19: { /* line(x1,y1,x2,y2[,fill[,outlineSize,outlineColor]]) */
        Val c = n >= 5 ? a[4] : pen_color;
        float os = n >= 6 ? a[5].f[0] : 0.0f;
        Val oc = n >= 7 ? a[6] : pen_color;
        fb_line(a[0].f[0], a[1].f[0], a[2].f[0], a[3].f[0], c, os, oc);
        return v_float(0.0f);
    }
    case 20: { /* rect(x,y,w,h[,fill[,outlineSize,outlineColor]]) */
        Val c = n >= 5 ? a[4] : pen_color;
        float os = n >= 6 ? a[5].f[0] : 0.0f;
        Val oc = n >= 7 ? a[6] : pen_color;
        fb_rect(a[0].f[0], a[1].f[0], a[2].f[0], a[3].f[0], c, os, oc);
        return v_float(0.0f);
    }
    case 21: { /* circle(cx,cy,r[,fill[,outlineSize,outlineColor]]) */
        Val c = n >= 4 ? a[3] : pen_color;
        float os = n >= 5 ? a[4].f[0] : 0.0f;
        Val oc = n >= 6 ? a[5] : pen_color;
        fb_circle(a[0].f[0], a[1].f[0], a[2].f[0], c, os, oc);
        return v_float(0.0f);
    }
    case 22: { /* triangle(a,b,c[,fill[,outlineSize,outlineColor]]) */
        Val c = n >= 4 ? a[3] : pen_color;
        float os = n >= 5 ? a[4].f[0] : 0.0f;
        Val oc = n >= 6 ? a[5] : pen_color;
        fb_triangle(a[0], a[1], a[2], c, os, oc);
        return v_float(0.0f);
    }
    /* ----- Bitmap-Puffer ----- */
    case 23: { /* bitmap(w,h) */
        if (nbm >= 16) error_at(0, "zu viele Bitmaps (max. 16)");
        Bmp *b = &bmaps[nbm];
        b->w = (int)a[0].f[0];
        b->h = (int)a[1].f[0];
        b->persist = 0;
        b->px = calloc((size_t)b->w * (size_t)b->h, sizeof(uint32_t));
        Val v;
        memset(&v, 0, sizeof(v));
        v.kind = V_BMP;
        v.ref = nbm;
        nbm++;
        return v;
    }
    case 24: { /* setpixel(b,x,y,color) */
        Bmp *b = &bmaps[a[0].ref];
        int x = (int)a[1].f[0];
        int y = (int)a[2].f[0];
        if (x >= 0 && y >= 0 && x < b->w && y < b->h)
            b->px[y * b->w + x] = pack_color(a[3]);
        return v_float(0.0f);
    }
    case 25: { /* getpixel(b,x,y) -> vec4 */
        Bmp *b = &bmaps[a[0].ref];
        int x = (int)a[1].f[0];
        int y = (int)a[2].f[0];
        uint32_t p = 0;
        if (x >= 0 && y >= 0 && x < b->w && y < b->h)
            p = b->px[y * b->w + x];
        return v_vec(4, ((p >> 16) & 255) / 255.0f,
                         ((p >> 8) & 255) / 255.0f,
                         (p & 255) / 255.0f, 1.0f);
    }
    case 26: { /* blit(b,x,y) */
        Bmp *b = &bmaps[a[0].ref];
        int ox = (int)a[1].f[0];
        int oy = (int)a[2].f[0];
        for (int y = 0; y < b->h; y++) {
            for (int x = 0; x < b->w; x++) {
                Val c;
                memset(&c, 0, sizeof(c));
                c.kind = V_V4;
                uint32_t p = b->px[y * b->w + x];
                c.f[0] = ((p >> 16) & 255) / 255.0f;
                c.f[1] = ((p >> 8) & 255) / 255.0f;
                c.f[2] = (p & 255) / 255.0f;
                fb_pixel(ox + x, oy + y, c);
            }
        }
        return v_float(0.0f);
    }
    case 27: { /* printxy(font,size,text,x,y) – TTF-Raster in den FB */
        if (ntext < 256) {
            TextOp *t = &texts[ntext++];
            t->x = a[3].f[0];
            t->y = a[4].f[0];
            t->size = a[1].f[0];
            t->cr = pen_color.f[0];
            t->cg = pen_color.f[1];
            t->cb = pen_color.f[2];
            t->ca = pen_color.f[3];
            snprintf(t->font, sizeof(t->font), "%.63s",
                     a[0].kind == V_STR ? pool[a[0].ref].sval : "fixed");
            snprintf(t->text, sizeof(t->text), "%.127s",
                     a[2].kind == V_STR ? pool[a[2].ref].sval : "");
        }
        return v_float(0.0f);
    }
    /* ----- Filter ----- */
    case 30: f_sobel(); return v_float(0.0f);
    case 31: f_gauss(); return v_float(0.0f);
    case 32: f_hadamard(); return v_float(0.0f);
    case 33: f_ghost(a[0].f[0]); return v_float(0.0f);
    /* ----- Kamera / Zoom ----- */
    case 34: return cam_pos;
    case 35:
        cam_pos = v_vec(3, a[0].f[0], a[1].f[0], a[2].f[0], 0.0f);
        return cam_pos;
    case 36:
        view_zoom = a[0].f[0];
        return v_float(view_zoom);
    case 37: {
        float z = a[2].f[0];
        view_zoom = z;
        view_ox = a[0].f[0] * (1.0f - z);
        view_oy = a[1].f[0] * (1.0f - z);
        return v_float(z);
    }
    /* ----- Stift: Farbe / Dicke ----- */
    case 38: {
        if (n == 1) {
            pen_color = a[0];
        } else if (n >= 3) {
            pen_color = v_vec(4, a[0].f[0], a[1].f[0], a[2].f[0],
                              n > 3 ? a[3].f[0] : 1.0f);
        }
        return pen_color;
    }
    case 39: {
        if (n == 1) brush_size = a[0].f[0];
        return v_float(brush_size);
    }
    /* ----- Eingabe / Video / Farbmodell ----- */
    case 40: /* mousepos() -> vec2 (Fensterkoordinaten) */
        return v_vec(2, g_mx, g_my, 0.0f, 0.0f);
    case 41: /* wheel() -> akkumuliertes Scroll-Delta */
        return v_float(g_wheel);
    case 42: /* video(slot) -> animiertes Bitmap (Standardquelle 0) */
        return f_video(n >= 1 ? (int)a[0].f[0] : 0);
    case 43: /* hsvacolor(h[,s[,v[,a]]]) -> vec4 */
        return f_hsva(a[0].f[0],
                      n >= 2 ? a[1].f[0] : 1.0f,
                      n >= 3 ? a[2].f[0] : 1.0f,
                      n >= 4 ? a[3].f[0] : 1.0f);
    case 44: { /* getticks() -> monotonic milliseconds */
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return v_float((float)(ts.tv_sec * 1000LL +
                               ts.tv_nsec / 1000000LL));
    }
    case 45: /* time() -> seconds since host start */
        return v_float(g_host_time);
    case 46: { /* alphamorph(a,b,alpha) -> vec4 */
        float alpha = n >= 3 ? a[2].f[0] : 0.0f;
        if (alpha < 0.0f) alpha = 0.0f;
        if (alpha > 1.0f) alpha = 1.0f;
        Val out;
        memset(&out, 0, sizeof(out));
        out.kind = V_V4;
        for (int i = 0; i < 4; i++)
            out.f[i] = a[0].f[i] + (a[1].f[i] - a[0].f[i]) * alpha;
        return out;
    }
    case 47: { /* alphablend(foreground,background,alpha) -> vec4 */
        float alpha = n >= 3 ? a[2].f[0] : a[0].f[3];
        if (alpha < 0.0f) alpha = 0.0f;
        if (alpha > 1.0f) alpha = 1.0f;
        Val out;
        memset(&out, 0, sizeof(out));
        out.kind = V_V4;
        for (int i = 0; i < 3; i++)
            out.f[i] = a[0].f[i] * alpha + a[1].f[i] * (1.0f - alpha);
        out.f[3] = 1.0f;
        return out;
    }
    case 48: /* packcolor(color) -> normalized vec4 */
        return a[0];
    }
    return v_float(0.0f);
}

/* ============================== X11-Host (maximiert, resizbar) ============================== */

#ifndef NO_X11

static unsigned int mask_shift_x(unsigned int mask)
{
    unsigned int s = 0;
    while (mask && !(mask & 1u)) {
        mask >>= 1;
        s++;
    }
    return s;
}

static XImage *host_ximage(Display *dpy, Visual *vis, int depth, int bpp,
                            int w, int h)
{
    char *buf = calloc((size_t)w * (size_t)h, 4u);
    if (!buf) return NULL;
    XImage *im = XCreateImage(dpy, vis, (unsigned int)depth, ZPixmap, 0,
                               buf, (unsigned int)w, (unsigned int)h, bpp, 0);
    if (!im) { free(buf); return NULL; }
    im->byte_order = ImageByteOrder(dpy);
    return im;
}

/* ---------- Mini-TTF-Rasterizer (eigener Parser ohne FreeType/libm) ----------
 * Tabellen (cmap/head/maxp/hhea/hmtx/loca/glyf), Format-4-cmap, einfache
 * und zusammengesetzte Glyphen, quadratische Unterteilung (6 Schritte) und
 * 4x-supersampelte Scanline-Coverage; die Coverage wird direkt in den
 * Framebuffer (GPU-Puffer) geblendet. */

typedef struct { uint32_t tag, offset, length; } TtfTable;

typedef struct {
    const unsigned char *data;
    size_t size;
    TtfTable cmap, head, maxp, hhea, hmtx, loca, glyf;
    size_t cmap_subtable;
    uint16_t upm, nglyph, hmetrics;
    int loca_fmt;
    int ready;
} MiniTtf;

typedef struct { double x1, y1, x2, y2; } TtfEdge;
typedef struct { TtfEdge *p; size_t n, cap; } TtfEdgeList;

static MiniTtf g_ttf;
static int g_ttf_loaded;

static uint16_t tt_u16(const unsigned char *p)
{
    return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}
static int16_t tt_s16(const unsigned char *p) { return (int16_t)tt_u16(p); }
static uint32_t tt_u32(const unsigned char *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
static uint32_t tt_tag(const char t[4])
{
    return ((uint32_t)(unsigned char)t[0] << 24) |
           ((uint32_t)(unsigned char)t[1] << 16) |
           ((uint32_t)(unsigned char)t[2] << 8) |
           (unsigned char)t[3];
}
static int tt_in(const MiniTtf *f, size_t o, size_t l)
{
    return o <= f->size && l <= f->size - o;
}
static int tt_table(MiniTtf *f, uint32_t tag, TtfTable *out)
{
    const unsigned char *d = f->data;
    if (!tt_in(f, 0, 12)) return -1;
    uint16_t count = tt_u16(d + 4);
    if (!tt_in(f, 12, (size_t)count * 16u)) return -1;
    for (uint16_t i = 0; i < count; ++i) {
        const unsigned char *r = d + 12u + (size_t)i * 16u;
        if (tt_u32(r) == tag) {
            out->tag = tag;
            out->offset = tt_u32(r + 8);
            out->length = tt_u32(r + 12);
            if (!tt_in(f, out->offset, out->length)) return -1;
            return 0;
        }
    }
    return -1;
}

static double tt_min(double a, double b) { return a < b ? a : b; }
static double tt_max(double a, double b) { return a > b ? a : b; }
static int tt_floor(double v) { int i = (int)v; return v < (double)i ? i - 1 : i; }
static int tt_ceil(double v)  { int i = (int)v; return v > (double)i ? i + 1 : i; }
static int tt_iround(double v) { return v >= 0.0 ? (int)(v + 0.5) : (int)(v - 0.5); }
static void tt_sort(double *a, size_t n)
{
    for (size_t i = 1; i < n; ++i) {
        double k = a[i];
        size_t j = i;
        while (j > 0 && a[j - 1] > k) { a[j] = a[j - 1]; --j; }
        a[j] = k;
    }
}

static int tt_load_data(MiniTtf *f, unsigned char *data, size_t size)
{
    memset(f, 0, sizeof(*f));
    f->data = data;
    f->size = size;
    if (!tt_in(f, 0, 12)) return -1;
    uint16_t tables = tt_u16(data + 4);
    if (!tt_in(f, 12, (size_t)tables * 16u) ||
        tt_table(f, tt_tag("cmap"), &f->cmap) != 0 ||
        tt_table(f, tt_tag("head"), &f->head) != 0 ||
        tt_table(f, tt_tag("maxp"), &f->maxp) != 0 ||
        tt_table(f, tt_tag("hhea"), &f->hhea) != 0 ||
        tt_table(f, tt_tag("hmtx"), &f->hmtx) != 0 ||
        tt_table(f, tt_tag("loca"), &f->loca) != 0 ||
        tt_table(f, tt_tag("glyf"), &f->glyf) != 0 ||
        f->head.length < 54 || f->maxp.length < 6 ||
        f->hhea.length < 36 || f->cmap.length < 4)
        return -1;
    f->upm = tt_u16(data + f->head.offset + 18);
    f->loca_fmt = tt_s16(data + f->head.offset + 50);
    f->nglyph = tt_u16(data + f->maxp.offset + 4);
    f->hmetrics = tt_u16(data + f->hhea.offset + 34);
    if (f->upm == 0 || f->nglyph == 0 || f->hmetrics == 0 ||
        f->hmetrics > f->nglyph ||
        (f->loca_fmt != 0 && f->loca_fmt != 1))
        return -1;
    if (!tt_in(f, f->loca.offset,
               (size_t)(f->nglyph + 1u) * (f->loca_fmt == 0 ? 2u : 4u)))
        return -1;
    if (!tt_in(f, f->hmtx.offset,
               (size_t)f->hmetrics * 4u +
               (size_t)(f->nglyph - f->hmetrics) * 2u))
        return -1;

    uint16_t encodings = tt_u16(data + f->cmap.offset + 2);
    if (!tt_in(f, f->cmap.offset + 4, (size_t)encodings * 8u)) return -1;
    for (uint16_t i = 0; i < encodings; ++i) {
        const unsigned char *rec = data + f->cmap.offset + 4u +
                                   (size_t)i * 8u;
        uint16_t platform = tt_u16(rec);
        uint16_t encoding = tt_u16(rec + 2);
        uint32_t offset = tt_u32(rec + 4);
        size_t sub = f->cmap.offset + offset;
        if (offset > f->cmap.length || f->cmap.length - offset < 2 ||
            !tt_in(f, sub, 2))
            continue;
        if (tt_u16(data + sub) == 4 &&
            (platform == 0 || (platform == 3 &&
                               (encoding == 1 || encoding == 10)))) {
            if (!tt_in(f, sub, 4)) continue;
            uint16_t length = tt_u16(data + sub + 2);
            if (length < 16 || length > f->cmap.length - offset ||
                !tt_in(f, sub, length))
                continue;
            uint16_t segments = (uint16_t)(tt_u16(data + sub + 6) / 2u);
            if (segments == 0 || 16u + (size_t)segments * 8u > length)
                continue;
            f->cmap_subtable = sub;
            f->ready = 1;
            return 0;
        }
    }
    return -1;
}

static int tt_load_file(MiniTtf *f, const char *path)
{
    FILE *fp = fopen(path, "rb");
    long length;
    unsigned char *data;
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0 || (length = ftell(fp)) < 0 ||
        length > 64L * 1024L * 1024L || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    data = malloc((size_t)length);
    if (!data) { fclose(fp); return -1; }
    if (fread(data, 1, (size_t)length, fp) != (size_t)length) {
        free(data); fclose(fp); return -1;
    }
    fclose(fp);
    if (tt_load_data(f, data, (size_t)length) != 0) {
        free(data);
        memset(f, 0, sizeof(*f));
        return -1;
    }
    return 0;
}

static void tt_close(MiniTtf *f)
{
    free((void *)f->data);
    memset(f, 0, sizeof(*f));
}

static int tt_open(MiniTtf *f, const char *preferred)
{
    tt_close(f);
    if (preferred && preferred[0] && strcmp(preferred, "fixed") != 0 &&
        tt_load_file(f, preferred) == 0 && f->ready)
        return 0;
    static const char *const defs[] = {
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"
    };
    for (size_t i = 0; i < sizeof(defs) / sizeof(defs[0]); ++i)
        if (tt_load_file(f, defs[i]) == 0 && f->ready) return 0;
    tt_close(f);
    return -1;
}

static uint16_t tt_glyph_index(const MiniTtf *f, uint32_t cp)
{
    const unsigned char *d = f->data;
    size_t base = f->cmap_subtable;
    if (!base || cp > 0xffffu) return 0;
    uint16_t nseg = (uint16_t)(tt_u16(d + base + 6) / 2u);
    size_t ends = base + 14;
    size_t starts = ends + (size_t)nseg * 2u + 2u;
    size_t deltas = starts + (size_t)nseg * 2u;
    size_t offsets = deltas + (size_t)nseg * 2u;
    for (uint16_t i = 0; i < nseg; ++i) {
        uint16_t end = tt_u16(d + ends + (size_t)i * 2u);
        uint16_t start = tt_u16(d + starts + (size_t)i * 2u);
        if (cp < start || cp > end) continue;
        int16_t delta = tt_s16(d + deltas + (size_t)i * 2u);
        uint16_t range = tt_u16(d + offsets + (size_t)i * 2u);
        if (range == 0) return (uint16_t)(cp + delta);
        size_t goff = offsets + (size_t)i * 2u + range +
                      (size_t)(cp - start) * 2u;
        if (!tt_in(f, goff, 2u)) return 0;
        uint16_t g = tt_u16(d + goff);
        if (g == 0) return 0;
        g = (uint16_t)(g + delta);
        return g < f->nglyph ? g : 0;
    }
    return 0;
}

static int tt_glyph_offsets(const MiniTtf *f, uint16_t glyph,
                            size_t *start, size_t *end)
{
    size_t es = f->loca_fmt == 0 ? 2u : 4u;
    size_t first = f->loca.offset + (size_t)glyph * es;
    size_t second = first + es;
    uint32_t rs, re_;
    if (glyph >= f->nglyph || !tt_in(f, first, es * 2u)) return -1;
    if (f->loca_fmt == 0) {
        rs = (uint32_t)tt_u16(f->data + first) * 2u;
        re_ = (uint32_t)tt_u16(f->data + second) * 2u;
    } else {
        rs = tt_u32(f->data + first);
        re_ = tt_u32(f->data + second);
    }
    if (rs > re_ || re_ > f->glyf.length) return -1;
    *start = (size_t)f->glyf.offset + rs;
    *end = (size_t)f->glyf.offset + re_;
    return 0;
}

static int tt_edge(TtfEdgeList *e, double x1, double y1, double x2, double y2)
{
    if (e->n == e->cap) {
        size_t c = e->cap == 0 ? 64 : e->cap * 2;
        TtfEdge *r;
        if (c > 65536u) return -1;
        r = realloc(e->p, c * sizeof(*r));
        if (!r) return -1;
        e->p = r;
        e->cap = c;
    }
    e->p[e->n].x1 = x1; e->p[e->n].y1 = y1;
    e->p[e->n].x2 = x2; e->p[e->n].y2 = y2;
    ++e->n;
    return 0;
}

static int tt_quadratic(TtfEdgeList *e, double sx, double sy,
                        double cx, double cy, double ex, double ey)
{
    double px = sx, py = sy;
    for (int step = 1; step <= 6; ++step) {
        double t = (double)step / 6.0;
        double it = 1.0 - t;
        double nx = it * it * sx + 2.0 * it * t * cx + t * t * ex;
        double ny = it * it * sy + 2.0 * it * t * cy + t * t * ey;
        if (tt_edge(e, px, py, nx, ny) != 0) return -1;
        px = nx; py = ny;
    }
    return 0;
}

static int tt_simple(const MiniTtf *f, size_t start, size_t end,
                      double a, double b, double c, double d,
                      double tx, double ty, TtfEdgeList *edges)
{
    const unsigned char *base = f->data + start;
    if (end - start < 10) return -1;
    int16_t contours = tt_s16(base);
    if (contours < 0 || contours > 1024) return -1;
    if (contours == 0) return 0;
    if (!tt_in(f, start + 10, (size_t)contours * 2u + 2u)) return -1;

    uint16_t *ends = malloc((size_t)contours * sizeof(*ends));
    unsigned char *flags = NULL;
    typedef struct { double x, y; int on; } Pnt;
    Pnt *pts = NULL;
    size_t npts, cursor;
    int result = -1;
    if (!ends) goto done;

    cursor = start + 10;
    for (int i = 0; i < contours; ++i) {
        ends[i] = tt_u16(f->data + cursor);
        cursor += 2;
        if (i > 0 && ends[i] <= ends[i - 1]) goto done;
    }
    npts = (size_t)ends[contours - 1] + 1u;
    if (npts > 32768u || !tt_in(f, cursor, 2)) goto done;
    uint16_t instructions = tt_u16(f->data + cursor);
    cursor += 2;
    if (!tt_in(f, cursor, instructions)) goto done;
    cursor += instructions;

    flags = malloc(npts);
    pts = malloc(npts * sizeof(*pts));
    if (!flags || !pts) goto done;

    for (size_t i = 0; i < npts;) {
        if (!tt_in(f, cursor, 1)) goto done;
        unsigned char flag = f->data[cursor++];
        flags[i++] = flag;
        if (flag & 8u) {
            if (!tt_in(f, cursor, 1)) goto done;
            unsigned int repeats = f->data[cursor++];
            if (i + repeats > npts) goto done;
            for (unsigned int k = 0; k < repeats; ++k) flags[i++] = flag;
        }
    }
    int32_t coordinate = 0;
    for (size_t i = 0; i < npts; ++i) {
        unsigned char flag = flags[i];
        int32_t delta = 0;
        if (flag & 2u) {
            if (!tt_in(f, cursor, 1)) goto done;
            delta = f->data[cursor++];
            if (!(flag & 16u)) delta = -delta;
        } else if (!(flag & 16u)) {
            if (!tt_in(f, cursor, 2)) goto done;
            delta = tt_s16(f->data + cursor);
            cursor += 2;
        }
        coordinate += delta;
        pts[i].x = (double)coordinate;
        pts[i].on = (flag & 1u) != 0;
    }
    coordinate = 0;
    for (size_t i = 0; i < npts; ++i) {
        unsigned char flag = flags[i];
        int32_t delta = 0;
        if (flag & 4u) {
            if (!tt_in(f, cursor, 1)) goto done;
            delta = f->data[cursor++];
            if (!(flag & 32u)) delta = -delta;
        } else if (!(flag & 32u)) {
            if (!tt_in(f, cursor, 2)) goto done;
            delta = tt_s16(f->data + cursor);
            cursor += 2;
        }
        coordinate += delta;
        double ox = pts[i].x, oy = (double)coordinate;
        pts[i].x = a * ox + c * oy + tx;
        pts[i].y = b * ox + d * oy + ty;
    }

    size_t cstart = 0;
    for (int contour = 0; contour < contours; ++contour) {
        size_t cend = ends[contour];
        size_t count = cend - cstart + 1u;
        Pnt first = pts[cstart];
        Pnt last = pts[cend];
        Pnt origin;
        size_t index, consumed, proc;
        if (first.on) {
            origin = first; index = 1; consumed = 1; proc = count;
        } else if (last.on) {
            origin = last; index = 0; consumed = 0; proc = count - 1u;
        } else {
            origin.x = (last.x + first.x) * 0.5;
            origin.y = (last.y + first.y) * 0.5;
            origin.on = 1;
            index = 0; consumed = 0; proc = count;
        }
        Pnt cur = origin;
        while (consumed < proc) {
            Pnt point = pts[cstart + (index % count)];
            ++index; ++consumed;
            if (point.on) {
                if (tt_edge(edges, cur.x, cur.y, point.x, point.y) != 0)
                    goto done;
                cur = point;
            } else {
                Pnt next = pts[cstart + (index % count)];
                Pnt target;
                if (next.on) {
                    target = next;
                    ++index; ++consumed;
                } else {
                    target.x = (point.x + next.x) * 0.5;
                    target.y = (point.y + next.y) * 0.5;
                    target.on = 1;
                }
                if (tt_quadratic(edges, cur.x, cur.y,
                                 point.x, point.y, target.x, target.y) != 0)
                    goto done;
                cur = target;
            }
        }
        if (tt_edge(edges, cur.x, cur.y, origin.x, origin.y) != 0)
            goto done;
        cstart = cend + 1u;
    }
    result = 0;
done:
    free(ends);
    free(pts);
    free(flags);
    return result;
}

static int tt_collect(const MiniTtf *f, uint16_t glyph,
                       double a, double b, double c, double d,
                       double tx, double ty, unsigned depth, TtfEdgeList *edges)
{
    size_t start, end;
    if (depth > 8 || tt_glyph_offsets(f, glyph, &start, &end) != 0) return -1;
    if (start == end) return 0;
    if (end - start < 10) return -1;
    int16_t contours = tt_s16(f->data + start);
    if (contours >= 0)
        return tt_simple(f, start, end, a, b, c, d, tx, ty, edges);

    size_t cursor = start + 10;
    int keep = 1;
    while (keep) {
        if (!tt_in(f, cursor, 4)) return -1;
        unsigned flags = tt_u16(f->data + cursor);
        uint16_t component = tt_u16(f->data + cursor + 2);
        cursor += 4;
        int arg1, arg2;
        if (flags & 1u) {
            if (!tt_in(f, cursor, 4)) return -1;
            arg1 = tt_s16(f->data + cursor);
            arg2 = tt_s16(f->data + cursor + 2);
            cursor += 4;
        } else {
            if (!tt_in(f, cursor, 2)) return -1;
            arg1 = (int8_t)f->data[cursor];
            arg2 = (int8_t)f->data[cursor + 1];
            cursor += 2;
        }
        if (!(flags & 2u)) return -1;
        double ca = 1.0, cb = 0.0, cc = 0.0, cd = 1.0;
        if (flags & 8u) {
            if (!tt_in(f, cursor, 2)) return -1;
            ca = cd = (double)tt_s16(f->data + cursor) / 16384.0;
            cursor += 2;
        } else if (flags & 64u) {
            if (!tt_in(f, cursor, 4)) return -1;
            ca = (double)tt_s16(f->data + cursor) / 16384.0;
            cd = (double)tt_s16(f->data + cursor + 2) / 16384.0;
            cursor += 4;
        } else if (flags & 128u) {
            if (!tt_in(f, cursor, 8)) return -1;
            ca = (double)tt_s16(f->data + cursor) / 16384.0;
            cb = (double)tt_s16(f->data + cursor + 2) / 16384.0;
            cc = (double)tt_s16(f->data + cursor + 4) / 16384.0;
            cd = (double)tt_s16(f->data + cursor + 6) / 16384.0;
            cursor += 8;
        }
        double na = a * ca + c * cb;
        double nb = b * ca + d * cb;
        double nc = a * cc + c * cd;
        double nd = b * cc + d * cd;
        double ntx = a * (double)arg1 + c * (double)arg2 + tx;
        double nty = b * (double)arg1 + d * (double)arg2 + ty;
        if (tt_collect(f, component, na, nb, nc, nd, ntx, nty,
                       depth + 1, edges) != 0)
            return -1;
        keep = (flags & 32u) ? 1 : 0;
    }
    return 0;
}

static int tt_raster(const MiniTtf *f, uint16_t glyph, int pen_x, int baseline,
                     double scale, Val col)
{
    TtfEdgeList edges = {0};
    if (tt_collect(f, glyph, scale, 0.0, 0.0, -scale,
                   (double)pen_x, (double)baseline, 0, &edges) != 0) {
        free(edges.p);
        return -1;
    }
    if (!edges.n) { free(edges.p); return 0; }

    int min_x = 32767, max_x = -32768;
    int min_y = 32767, max_y = -32768;
    for (size_t i = 0; i < edges.n; ++i) {
        TtfEdge e = edges.p[i];
        int l = tt_floor(tt_min(e.x1, e.x2));
        int r = tt_ceil(tt_max(e.x1, e.x2));
        int t = tt_floor(tt_min(e.y1, e.y2));
        int b = tt_ceil(tt_max(e.y1, e.y2));
        if (l < min_x) min_x = l;
        if (r > max_x) max_x = r;
        if (t < min_y) min_y = t;
        if (b > max_y) max_y = b;
    }
    if (max_x - min_x > 160 || max_y - min_y > 160) {
        free(edges.p);
        return -1;
    }

    static unsigned char cov[160 * 160];
    memset(cov, 0, sizeof(cov));
    int bw = max_x - min_x;
    double *cross = malloc(edges.n * sizeof(*cross));
    if (!cross) { free(edges.p); return -1; }

    for (int y = min_y; y < max_y; ++y) {
        for (int sy = 0; sy < 4; ++sy) {
            double yv = (double)y + ((double)sy + 0.5) * 0.25;
            size_t cnt = 0;
            for (size_t i = 0; i < edges.n; ++i) {
                TtfEdge e = edges.p[i];
                int up = (e.y1 <= yv && e.y2 > yv) ||
                         (e.y2 <= yv && e.y1 > yv);
                if (up) {
                    cross[cnt++] = e.x1 + (yv - e.y1) *
                        (e.x2 - e.x1) / (e.y2 - e.y1);
                }
            }
            tt_sort(cross, cnt);
            for (size_t k = 0; k + 1 < cnt; k += 2) {
                double l = cross[k], r = cross[k + 1];
                for (int x = tt_floor(l); x < tt_ceil(r); ++x) {
                    for (int sx = 0; sx < 4; ++sx) {
                        double xv = (double)x + ((double)sx + 0.5) * 0.25;
                        if (xv >= l && xv < r && x >= min_x && x < max_x) {
                            size_t idx = (size_t)(y - min_y) *
                                         (size_t)bw + (size_t)(x - min_x);
                            if (cov[idx] < 16) ++cov[idx];
                        }
                    }
                }
            }
        }
    }
    free(cross);

    for (int y = min_y; y < max_y; ++y)
        for (int x = min_x; x < max_x; ++x) {
            unsigned int amount = cov[(size_t)(y - min_y) *
                                      (size_t)bw + (size_t)(x - min_x)];
            if (amount) fb_blend(x, y, col, (float)amount / 16.0f);
        }
    free(edges.p);
    return 0;
}

static uint32_t tt_utf8(const unsigned char **cursor,
                        const unsigned char *end)
{
    const unsigned char *p = *cursor;
    if (p >= end) return 0;
    uint32_t v;
    if (p[0] < 0x80u) { *cursor = p + 1; return p[0]; }
    if ((p[0] & 0xe0u) == 0xc0u && p + 1 < end &&
        (p[1] & 0xc0u) == 0x80u) {
        v = ((uint32_t)(p[0] & 0x1fu) << 6) | (p[1] & 0x3fu);
        *cursor = p + 2; return v;
    }
    if ((p[0] & 0xf0u) == 0xe0u && p + 2 < end &&
        (p[1] & 0xc0u) == 0x80u && (p[2] & 0xc0u) == 0x80u) {
        v = ((uint32_t)(p[0] & 0x0fu) << 12) |
            ((uint32_t)(p[1] & 0x3fu) << 6) | (p[2] & 0x3fu);
        *cursor = p + 3; return v;
    }
    if ((p[0] & 0xf8u) == 0xf0u && p + 3 < end &&
        (p[1] & 0xc0u) == 0x80u && (p[2] & 0xc0u) == 0x80u &&
        (p[3] & 0xc0u) == 0x80u) {
        v = ((uint32_t)(p[0] & 7u) << 18) |
            ((uint32_t)(p[1] & 0x3fu) << 12) |
            ((uint32_t)(p[2] & 0x3fu) << 6) | (p[3] & 0x3fu);
        *cursor = p + 4; return v;
    }
    *cursor = p + 1;
    return 0xfffdu;
}

static void tt_draw_op(const TextOp *t)
{
    if (!g_ttf_loaded) {
        tt_open(&g_ttf, t->font);
        g_ttf_loaded = 1;
    }
    if (!g_ttf.ready) return;

    Val col;
    memset(&col, 0, sizeof(col));
    col.kind = V_V4;
    col.f[0] = t->cr; col.f[1] = t->cg;
    col.f[2] = t->cb; col.f[3] = t->ca;

    double scale = (double)t->size / (double)g_ttf.upm;
    int pen_x = (int)t->x;
    int baseline = (int)t->y + tt_iround((double)t->size * 0.78);
    const unsigned char *s = (const unsigned char *)t->text;
    const unsigned char *end = s + strlen(t->text);

    while (s < end) {
        uint32_t cp = tt_utf8(&s, end);
        uint16_t glyph = tt_glyph_index(&g_ttf, cp);
        uint16_t metric = glyph < g_ttf.hmetrics
                              ? glyph
                              : (uint16_t)(g_ttf.hmetrics - 1u);
        size_t mo = g_ttf.hmtx.offset + (size_t)metric * 4u;
        uint16_t advance = tt_u16(g_ttf.data + mo);
        tt_raster(&g_ttf, glyph, pen_x, baseline, scale, col);
        pen_x += tt_iround((double)advance * scale);
    }
}

static void text_flush(void)
{
    for (int i = 0; i < ntext; ++i) tt_draw_op(&texts[i]);
}

static int run_host(void)
{
    Display *dpy = XOpenDisplay(NULL);
    if (!dpy) {
        fprintf(stderr, "[gc] kein X-Display verfügbar; bitte --check/-o nutzen.\n");
        return 1;
    }
    int screen = DefaultScreen(dpy);
    Visual *vis = DefaultVisual(dpy, screen);
    Window root = RootWindow(dpy, screen);
    int sw = DisplayWidth(dpy, screen);
    int sh = DisplayHeight(dpy, screen);

    Window win = XCreateSimpleWindow(dpy, root, 0, 0,
                                     (unsigned int)sw, (unsigned int)sh,
                                     1, BlackPixel(dpy, screen),
                                     BlackPixel(dpy, screen));
    {
        XSizeHints *hints = XAllocSizeHints();
        if (hints) {
            hints->flags = PSize | PBaseSize | PMinSize;
            hints->width = sw; hints->height = sh;
            hints->base_width = sw; hints->base_height = sh;
            hints->min_width = 320; hints->min_height = 200;
            XSetWMNormalHints(dpy, win, hints);
            XFree(hints);
        }
    }

    Atom a_state = XInternAtom(dpy, "_NET_WM_STATE", False);
    Atom a_vmax  = XInternAtom(dpy, "_NET_WM_STATE_MAXIMIZED_VERT", False);
    Atom a_hmax  = XInternAtom(dpy, "_NET_WM_STATE_MAXIMIZED_HORZ", False);
    unsigned long sv[2] = { (unsigned long)a_vmax, (unsigned long)a_hmax };
    XChangeProperty(dpy, win, a_state, XA_ATOM, 32, PropModeReplace,
                    (unsigned char *)sv, 2);

    Atom wm_delete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(dpy, win, &wm_delete, 1);
    XStoreName(dpy, win, "gc Host – 2D-Shapes/Bitmaps/Text, maximiert, resizbar");
    XSelectInput(dpy, win, ExposureMask | KeyPressMask | StructureNotifyMask |
                 PointerMotionMask | ButtonPressMask);
    XMapWindow(dpy, win);

    {
        XClientMessageEvent cm;
        memset(&cm, 0, sizeof(cm));
        cm.type = ClientMessage;
        cm.window = win;
        cm.message_type = a_state;
        cm.format = 32;
        cm.data.l[0] = 1; /* _NET_WM_STATE_ADD */
        cm.data.l[1] = (long)a_vmax;
        cm.data.l[2] = (long)a_hmax;
        cm.data.l[3] = 1;
        cm.data.l[4] = 0;
        XSendEvent(dpy, root, False,
                   SubstructureRedirectMask | SubstructureNotifyMask,
                   (XEvent *)&cm);
        XFlush(dpy);
    }

    GC gc = XCreateGC(dpy, win, 0, NULL);

    int depth = DefaultDepth(dpy, screen);
    int bpp = (depth <= 8) ? 8 : (depth <= 16) ? 16 : 32;
    int win_w = sw, win_h = sh;
    g_fbw = win_w; g_fbh = win_h;
    g_fb = calloc((size_t)win_w * (size_t)win_h, sizeof(uint32_t));
    XImage *img = host_ximage(dpy, vis, depth, bpp, win_w, win_h);
    if (!g_fb || !img) {
        fprintf(stderr, "[gc] Bildpuffer-Allokation fehlgeschlagen\n");
        if (img) XDestroyImage(img);
        free(g_fb);
        XFreeGC(dpy, gc);
        XDestroyWindow(dpy, win);
        XCloseDisplay(dpy);
        return 1;
    }

    unsigned int rs = mask_shift_x(vis->red_mask);
    unsigned int gs = mask_shift_x(vis->green_mask);
    unsigned int bs = mask_shift_x(vis->blue_mask);

    FnDef *mainfn = NULL;
    for (int i = 0; i < nfns; i++)
        if (strcmp(fns[i].name, "main") == 0) { mainfn = &fns[i]; break; }

    bool running = true;
    long frame = 0;
    double t0 = now_sec();

    pen_color = v_vec(4, 1.0f, 1.0f, 1.0f, 1.0f);
    cam_pos = v_vec(3, 0.0f, 0.0f, 1.0f, 0.0f);
    brush_size = 1.0f;
    view_zoom = 1.0f;
    view_ox = 0.0f;
    view_oy = 0.0f;

    while (running) {
        while (XPending(dpy) > 0) {
            XEvent ev;
            XNextEvent(dpy, &ev);
            if (ev.type == ClientMessage &&
                (Atom)ev.xclient.data.l[0] == wm_delete) {
                running = false;
            } else if (ev.type == KeyPress) {
                KeySym ks = XLookupKeysym(&ev.xkey, 0);
                if (ks == XK_q || ks == XK_Escape) running = false;
            } else if (ev.type == MotionNotify) {
                g_mx = (float)ev.xmotion.x;
                g_my = (float)ev.xmotion.y;
            } else if (ev.type == ButtonPress) {
                if (ev.xbutton.button == Button4) g_wheel += 1.0f;
                else if (ev.xbutton.button == Button5) g_wheel -= 1.0f;
            } else if (ev.type == ConfigureNotify) {
                int nw = ev.xconfigure.width;
                int nh = ev.xconfigure.height;
                if (nw > 0 && nh > 0 && (nw != win_w || nh != win_h)) {
                    XImage *ni = host_ximage(dpy, vis, depth, bpp, nw, nh);
                    uint32_t *nb = calloc((size_t)nw * (size_t)nh,
                                          sizeof(uint32_t));
                    if (ni && nb) {
                        XDestroyImage(img);
                        free(g_fb);
                        free(tmp_fb); tmp_fb = NULL; tmp_w = tmp_h = 0;
                        free(prev_fb); prev_fb = NULL; prev_w = prev_h = 0;
                        img = ni;
                        g_fb = nb;
                        win_w = nw; win_h = nh;
                        g_fbw = nw; g_fbh = nh;
                    } else {
                        if (ni) XDestroyImage(ni);
                        free(nb);
                    }
                }
            }
        }

        ntext = 0;
        for (int i = 0; i < nbm; i++) {
            if (!bmaps[i].persist) {
                free(bmaps[i].px);
                bmaps[i].px = NULL;
            }
        }
        nbm = 0;
        host_reset_globals();
        g_host_time = (float)(now_sec() - t0);
        {
            GlobalDef *g = global_find("uRes");
            if (g) gvals[g->slot] = v_vec(2, (float)win_w, (float)win_h, 0.0f, 0.0f);
            g = global_find("uTime");
            if (g) gvals[g->slot] = v_float(g_host_time);
        }
        if (mainfn) call_user(mainfn, NULL, 0);

        /* TTF-Glyphen direkt in den Framebuffer rastern (GPU-Puffer),
         * danach erst die Pufferaufnahme ins XImage. */
        text_flush();

        for (int y = 0; y < win_h; y++) {
            for (int x = 0; x < win_w; x++) {
                uint32_t c = g_fb[y * win_w + x];
                unsigned long pix =
                    (((c >> 16) & 0xFFu) << rs) |
                    (((c >> 8)  & 0xFFu) << gs) |
                    (( c        & 0xFFu) << bs);
                XPutPixel(img, x, y, pix);
            }
        }
        XPutImage(dpy, win, gc, img, 0, 0, 0, 0,
                  (unsigned int)win_w, (unsigned int)win_h);
        XFlush(dpy);
        frame++;
        /* bewusst kein Sleep: Hoechstframerate */
    }

    XDestroyImage(img);
    free(g_fb);
    XFreeGC(dpy, gc);
    XDestroyWindow(dpy, win);
    XCloseDisplay(dpy);
    printf("[gc] X11-Host: %ld Frame(s) beendet\n", frame);
    return 0;
}

#else

static int run_host(void)
{
    fprintf(stderr, "[gc] ohne X11 gebaut (-DNO_X11); kein Host-Fenster.\n");
    return 1;
}

#endif

/* ============================== Demoshader ============================== */

/* GPU-C-Grafik-Standardbibliothek.
 * Alle Funktionen werden in der gC-Sprache ausgedrueckt.  Die nativen
 * Builtins am Ende liefern die Rueckgabewerte und schreiben auf den
 * framebuffer; stdlib_str kann von Anwendungen als Quellvorspann verwendet
 * werden und ist absichtlich eine einzelne eingebettete GPU-C-Quelle.
 */
static const char stdlib_str[] =
"/* gpu-c graphics standard library */\n"
"\n"
"/* Grundfarben und Zeichenprimitive */\n"
"void gc_fill(vec4 color) { fill(color); }\n"
"void gc_clear() { clear(); }\n"
"void gc_point(float x, float y) { point(x, y); }\n"
"void gc_putpixel(float x, float y, vec4 color) { putpixel(x, y, color); }\n"
"\n"
"void gc_line(float x1, float y1, float x2, float y2, vec4 color) {\n"
"    line(x1, y1, x2, y2, color);\n"
"}\n"
"void gc_line_outline(float x1, float y1, float x2, float y2,\n"
"                     vec4 color, float outlineSize, vec4 outlineColor) {\n"
"    line(x1, y1, x2, y2, color, outlineSize, outlineColor);\n"
"}\n"
"\n"
"void gc_rect(float x, float y, float w, float h, vec4 color) {\n"
"    rect(x, y, w, h, color);\n"
"}\n"
"void gc_rect_outline(float x, float y, float w, float h,\n"
"                     vec4 color, float outlineSize, vec4 outlineColor) {\n"
"    rect(x, y, w, h, color, outlineSize, outlineColor);\n"
"}\n"
"\n"
"void gc_circle(float cx, float cy, float radius, vec4 color) {\n"
"    circle(cx, cy, radius, color);\n"
"}\n"
"void gc_circle_outline(float cx, float cy, float radius,\n"
"                       vec4 color, float outlineSize, vec4 outlineColor) {\n"
"    circle(cx, cy, radius, color, outlineSize, outlineColor);\n"
"}\n"
"\n"
"void gc_triangle(vec2 a, vec2 b, vec2 c, vec4 color) {\n"
"    triangle(a, b, c, color);\n"
"}\n"
"void gc_triangle_outline(vec2 a, vec2 b, vec2 c,\n"
"                         vec4 color, float outlineSize, vec4 outlineColor) {\n"
"    triangle(a, b, c, color, outlineSize, outlineColor);\n"
"}\n"
"\n"
"/* Bitmap-Puffer */\n"
"int gc_bitmap(float width, float height) {\n"
"    return bitmap(width, height);\n"
"}\n"
"void gc_setpixel(int bmp, float x, float y, vec4 color) {\n"
"    setpixel(bmp, x, y, color);\n"
"}\n"
"vec4 gc_getpixel(int bmp, float x, float y) {\n"
"    return getpixel(bmp, x, y);\n"
"}\n"
"void gc_blit(int bmp, float x, float y) {\n"
"    blit(bmp, x, y);\n"
"}\n"
"\n"
"/* Text und eingebettete Assets */\n"
"void gc_printxy(string font, float size, string text, float x, float y) {\n"
"    printxy(font, size, text, x, y);\n"
"}\n"
"void gc_text(float size, string text, float x, float y) {\n"
"    printxy(\"default_font\", size, text, x, y);\n"
"}\n"
"\n"
"/* Bildfilter und Nachzieheffekt */\n"
"void gc_sobel() { sobel(); }\n"
"void gc_gauss(float radius) { gauss(radius); }\n"
"void gc_hadamard() { hadamard(); }\n"
"void gc_ghost(float alpha) { ghost(alpha); }\n"
"\n"
"/* Kamera, Ansicht und Stift */\n"
"vec3 gc_camerapos() { return camerapos(); }\n"
"vec3 gc_camera(float x, float y, float z) {\n"
"    camera(x, y, z);\n"
"    return camerapos();\n"
"}\n"
"float gc_zoom(float zoom) { zoom(zoom); return zoom; }\n"
"float gc_zoomat(float x, float y, float zoom) {\n"
"    zoomat(x, y, zoom);\n"
"    return zoom;\n"
"}\n"
"vec4 gc_pen(vec4 color) { vec4 result = pen(color); return result; }\n"
"float gc_brush(float size) { brush(size); return size; }\n"
"\n"
"/* Eingabe und Video */\n"
"vec2 gc_mousepos() { return mousepos(); }\n"
"float gc_wheel() { return wheel(); }\n"
"int gc_video(float slot) { return video(slot); }\n"
"\n"
"/* Farbkonvertierung */\n"
"vec4 gc_hsv(float h, float s, float v, float a) {\n"
"    return hsvacolor(h, s, v, a);\n"
"}\n"
"vec4 gc_hsv_opaque(float h, float s, float v) {\n"
"    return hsvacolor(h, s, v, 1.0);\n"
"}\n"
"\n"
"/* Kleine Grafik-Hilfsfunktionen */\n"
"float gc_clamp01(float value) { return clamp(value, 0.0, 1.0); }\n"
"float gc_lerp(float a, float b, float t) { return mix(a, b, t); }\n"
"vec4 gc_lerp_color(vec4 a, vec4 b, float t) { return mix(a, b, t); }\n"
"float gc_getticks() { return getticks(); }\n"
"float gc_time() { return time(); }\n"
"vec4 gc_alphamorph(vec4 a, vec4 b, float alpha) {\n"
"    return alphamorph(a, b, alpha);\n"
"}\n"
"float gc_distance(vec2 a, vec2 b) {\n"
"    vec2 d = b - a;\n"
"    return length(d);\n"
"}\n"
"float gc_circle_sdf(vec2 point, vec2 center, float radius) {\n"
"    return length(point - center) - radius;\n"
"}\n"
"float gc_rect_sdf(vec2 point, vec2 center, vec2 size) {\n"
"    vec2 d = abs(point - center) - size * 0.5;\n"
"    float outside = length(max(d, vec2(0.0, 0.0)));\n"
"    return outside + min(max(d.x, d.y), 0.0);\n"
"}\n"
"\n"
"/* Framebuffer-, Bitmap-, Text-, Filter- und Zustandsroutinen in GPU-C */\n"
"vec4 gc_pack_color(vec4 color) { return packcolor(color); }\n"
"void gc_fb_pixel(float x, float y, vec4 color) {\n"
"    putpixel(x, y, color);\n"
"}\n"
"void gc_fb_blend(float x, float y, vec4 color, float alpha) {\n"
"    putpixel(x, y, alphablend(color, vec4(0.0, 0.0, 0.0, 1.0), alpha));\n"
"}\n"
"void gc_fb_clear(vec4 color) { fill(color); }\n"
"void gc_fb_line_thick(float x1, float y1, float x2, float y2,\n"
"                      vec4 color, float thickness) {\n"
"    line(x1, y1, x2, y2, color, thickness, color);\n"
"}\n"
"void gc_fb_line(float x1, float y1, float x2, float y2,\n"
"                vec4 color, float outlineSize, vec4 outlineColor) {\n"
"    line(x1, y1, x2, y2, color, outlineSize, outlineColor);\n"
"}\n"
"void gc_fb_rect_fill(float x, float y, float w, float h, vec4 color) {\n"
"    rect(x, y, w, h, color);\n"
"}\n"
"void gc_fb_rect(float x, float y, float w, float h,\n"
"                vec4 color, float outlineSize, vec4 outlineColor) {\n"
"    rect(x, y, w, h, color, outlineSize, outlineColor);\n"
"}\n"
"void gc_fb_circle_fill(float cx, float cy, float radius, vec4 color) {\n"
"    circle(cx, cy, radius, color);\n"
"}\n"
"void gc_fb_circle(float cx, float cy, float radius,\n"
"                  vec4 color, float outlineSize, vec4 outlineColor) {\n"
"    circle(cx, cy, radius, color, outlineSize, outlineColor);\n"
"}\n"
"float gc_edge_fn(vec2 a, vec2 b, vec2 p) {\n"
"    vec2 ab = b - a;\n"
"    vec2 ap = p - a;\n"
"    return ab.x * ap.y - ab.y * ap.x;\n"
"}\n"
"void gc_fb_triangle(vec2 a, vec2 b, vec2 c,\n"
"                    vec4 color, float outlineSize, vec4 outlineColor) {\n"
"    triangle(a, b, c, color, outlineSize, outlineColor);\n"
"}\n"
"void gc_shape_pixel(float x, float y, vec4 color) {\n"
"    point(x, y);\n"
"    putpixel(x, y, color);\n"
"}\n"
"float gc_tx_x(float x) { return x * zoom(1.0); }\n"
"float gc_tx_y(float y) { return y * zoom(1.0); }\n"
"float gc_luminance(vec4 color) {\n"
"    return color.x * 0.299 + color.y * 0.587 + color.z * 0.114;\n"
"}\n"
"vec4 gc_gray(float luminance) {\n"
"    float v = clamp(luminance, 0.0, 1.0);\n"
"    return vec4(v, v, v, 1.0);\n"
"}\n"
"void gc_filter_sobel() { sobel(); }\n"
"void gc_filter_gauss(float radius) { gauss(radius); }\n"
"void gc_filter_hadamard() { hadamard(); }\n"
"void gc_filter_ghost(float alpha) { ghost(alpha); }\n"
"vec4 gc_hsva(float h, float s, float v, float alpha) {\n"
"    return hsvacolor(h, s, v, alpha);\n"
"}\n"
"int gc_video_source(float slot) { return video(slot); }\n"
"void gc_text_operation(string font, float size, string text,\n"
"                       float x, float y) {\n"
"    printxy(font, size, text, x, y);\n"
"}\n";

/* TTF-Mathematik als GPU-C-Quellcode. Die C-Funktionen unterhalb dienen
 * nur noch als Asset-Lade- und Low-Level-Raster-Builtin. Konturen, Bezier,
 * Glyphen-SDF und Textlayout werden hier in GPU-C berechnet.
 */
static const char ttf_str[] =
"/* TTF/Mathe GPU-C Bibliothek */\n"
"\n"
"vec4 gc_ttf_edge(float x1, float y1, float x2, float y2) {\n"
"    return vec4(x1, y1, x2, y2);\n"
"}\n"
"float gc_ttf_min(float a, float b) { return a < b ? a : b; }\n"
"float gc_ttf_max(float a, float b) { return a > b ? a : b; }\n"
"\n"
"vec4 gc_ttf_quadratic_point(vec4 start, vec4 control, vec4 end,\n"
"                            float t) {\n"
"    float it = 1.0 - t;\n"
"    float x = it * it * start.x + 2.0 * it * t * control.x + t * t * end.x;\n"
"    float y = it * it * start.y + 2.0 * it * t * control.y + t * t * end.y;\n"
"    return vec4(x, y, end.x, end.y);\n"
"}\n"
"\n"
"float gc_ttf_glyph_sdf(vec2 point, vec2 origin, float size) {\n"
"    vec2 p = point - origin;\n"
"    vec2 leftStem = vec2(p.x - size * 0.50, p.y + size * 0.50);\n"
"    vec2 left = vec2(leftStem.x, leftStem.y);\n"
"    vec2 rightStem = vec2(p.x - size * 0.50, p.y + size * 0.50);\n"
"    float stem = length(left - vec2(0.0, 0.0)) - size * 0.08;\n"
"    float crossbar = abs(p.y + size * 0.05) - size * 0.055;\n"
"    float xLimit = abs(p.x - size * 0.50) - size * 0.50;\n"
"    float outside = max(xLimit, crossbar);\n"
"    return min(stem, outside);\n"
"}\n"
"\n"
"vec2 gc_ttf_advance(vec2 pen, float advance, float scale) {\n"
"    return vec2(pen.x + advance * scale, pen.y);\n"
"}\n"
"\n"
"void gc_ttf_print(string font, float size, string text, float x, float y) {\n"
"    printxy(font, size, text, x, y);\n"
"}\n";

static const char DEMO_SRC[] =
"struct Light {\n"
"    vec3 pos;\n"
"    float intensity;\n"
"    int kind;\n"
"};\n"
"\n"
"const string AUTHOR = \"gC-demo\";\n"
"uniform vec2 uRes;\n"
"uniform float uTime;\n"
"uniform Light lights[2];\n"
"\n"
"float band(float x, float lo, float hi) {\n"
"    return clamp((x - lo) / (hi - lo), 0.0, 1.0);\n"
"}\n"
"\n"
"vec4 gpu_demo_light(vec2 uv) {\n"
"    note(AUTHOR);\n"
"    vec3 col = vec3(0.02, 0.05, 0.12);\n"
"    for (int i = 0; i < 2; i = i + 1) {\n"
"        vec3 d = lights[i].pos - vec3(uv.x, uv.y, 0.0);\n"
"        float r = length(d);\n"
"        float glow = lights[i].intensity / (0.15 + r * r);\n"
"        col = col + vec3(1.0, 0.55, 0.2) * glow;\n"
"    }\n"
"    vec2 p = uv - vec2(0.5, 0.5);\n"
"    col = col + vec3(0.1, 0.3, 0.8) * (1.0 - length(p));\n"
"    return vec4(col.x, col.y, col.z, 1.0);\n"
"}\n";

/* Host-Demo (eingebetteter String): Shapes mit Outline, Maus/Rad, Video, HSV. */
static const char DEMO_SHAPES_SRC[] =
"/* host_shapes.gc - lauffaehiger 2D-Host-Shader fuer gc --run\n"
" *\n"
" * Start:  gc --run examples/host_shapes.gc\n"
" * Fenster startet maximiert und ist frei resizbar; q / Esc beendet.\n"
" * Maus bewegt den Kreis, das Scrollrad vergroessert ihn.\n"
" * Zeigt: Shapes mit Umrandung (Groesse + Farbe), mousepos/wheel,\n"
" * video(0) als animierte Bitmap, hsvacolor(), Bitmap-Puffer, printxy().\n"
" *\n"
" * Weitere Filter einzeln am Ende von main() aktivieren:\n"
" *   sobel()        Kanten (Sobel 3x3)\n"
" *   gauss(1.0)     Gauss-Blur 3x3\n"
" *   hadamard()     Hadamard/Walsh-Hochpass 2x2\n"
" *   ghost(0.92)    Gespenster/Nachzieh-Persistenz\n"
" */\n"
"\n"
"uniform vec2 uRes;\n"
"uniform float uTime;\n"
"const string TITLE = \"gc host demo\";\n"
"\n"
"void gpu_demo_shapes() {\n"
"    fill(vec4(0.06, 0.07, 0.12, 1.0));\n"
"\n"
"    /* Eingabe: Mausposition und Rad; HSV-Farbe fuer den Mauskreis */\n"
"    vec2 mp = mousepos();\n"
"    float wh = wheel();\n"
"    vec4 hcol = hsvacolor(fract(uTime * 0.10), 0.80, 0.95, 1.0);\n"
"\n"
"    /* Kreis mit Umrandung: radius, Fuellfarbe, outlineSize, outlineColor */\n"
"    circle(mp.x, mp.y, 26.0 + wh * 8.0, hcol, 5.0,\n"
"           vec4(1.0, 1.0, 1.0, 1.0));\n"
"\n"
"    /* Rechteck mit Umrandung */\n"
"    rect(uRes.x * 0.05, uRes.y * 0.08, uRes.x * 0.18, uRes.y * 0.18,\n"
"         vec4(0.2, 0.75, 0.35, 1.0), 6.0, vec4(1.0, 0.9, 0.2, 1.0));\n"
"\n"
"    /* Linie mit Umrandungsstarke und -farbe */\n"
"    line(0.0, 0.0, mp.x, mp.y, vec4(0.9, 0.9, 1.0, 1.0), 3.0,\n"
"         vec4(1.0, 0.4, 0.2, 1.0));\n"
"\n"
"    /* Dreieck mit Umrandung */\n"
"    vec2 a = vec2(uRes.x * 0.15, uRes.y * 0.75);\n"
"    vec2 b = vec2(uRes.x * 0.50, uRes.y * 0.35);\n"
"    vec2 d = vec2(uRes.x * 0.85, uRes.y * 0.75);\n"
"    triangle(a, b, d, vec4(0.6, 0.25, 0.85, 1.0), 4.0,\n"
"             vec4(1.0, 1.0, 1.0, 1.0));\n"
"\n"
"    /* Manueller Bitmap-Puffer (Diagonale) */\n"
"    int bmp = bitmap(64, 64);\n"
"    for (int i = 0; i < 64; i = i + 1) {\n"
"        setpixel(bmp, i, i, vec4(1.0, 1.0, 0.2, 1.0));\n"
"        setpixel(bmp, 63 - i, i, vec4(0.2, 1.0, 1.0, 1.0));\n"
"    }\n"
"    blit(bmp, uRes.x * 0.70, uRes.y * 0.70);\n"
"\n"
"    /* Video-Quelle: bitmap video(0), animiert pro Frame */\n"
"    int vid = video(0);\n"
"    blit(vid, 40.0, uRes.y - 70.0);\n"
"\n"
"    /* Kamera/Zoom/Stift wie zuvor */\n"
"    camera(0.0, 0.0, 2.0);\n"
"    vec3 cp = camerapos();\n"
"    zoom(1.0);\n"
"    pen(cp.x, cp.y, 1.0);\n"
"    brush(3.0);\n"
"    point(uRes.x * 0.30, uRes.y * 0.30);\n"
"\n"
"    printxy(\"arial.ttf\", 14.0, \"Das ist ein test\", 100.0, 100.0);\n"
"    note(TITLE);\n"
"\n"
"    ghost(0.92);\n"
"}\n"
"\n"
"/* Alpha-Morphing: Farben und Geometrie werden zeitgesteuert ueberblendet. */\n"
"void gpu_morph_animation() {\n"
"    float tm = time();\n"
"    float alpha = sin(tm * 1.20) * 0.5 + 0.5;\n"
"    vec4 from = hsvacolor(fract(tm * 0.08), 0.82, 0.95, 1.0);\n"
"    vec4 to = hsvacolor(fract(tm * 0.08 + 0.42), 0.72, 1.00, 1.0);\n"
"    vec4 morphColor = alphamorph(from, to, alpha);\n"
"\n"
"    gc_fill(vec4(0.035, 0.045, 0.085, 1.0));\n"
"\n"
"    vec2 center = vec2(width * 0.50, height * 0.50);\n"
"    float radiusA = 70.0 + sin(tm * 1.80) * 24.0;\n"
"    float radiusB = 132.0 - radiusA * 0.55;\n"
"    float radius = radiusA * (1.0 - alpha) + radiusB * alpha;\n"
"\n"
"    gc_circle(center.x - 90.0 * sin(tm * 0.70),\n"
"              center.y, radius * 0.70, morphColor);\n"
"    gc_circle(center.x + 90.0 * sin(tm * 0.70),\n"
"              center.y, radius * 0.70,\n"
"              gc_alphamorph(to, from, alpha));\n"
"    gc_circle_outline(center.x, center.y, radius,\n"
"                      morphColor, 5.0,\n"
"                      vec4(1.0, 1.0, 1.0, 1.0));\n"
"    gc_text(20.0, \"Alpha-Morph\", center.x - 70.0, center.y - radius - 30.0);\n"
"    ghost(0.94);\n"
"}\n"
"\n";

/* ttf.gc als eingebetteter String: Kanten-Tessellation + Builtins. */
static const char DEMO_TTF_SRC[] =
"/* ttf.gc – Sprach-Port der Mini-TTF-Pipeline in die gC-Sprache\n"
" *\n"
" * Der echte Binär-/Tabellen-Parser (cmap/head/loca/glyf, Zeiger und\n"
" * Datei-I/O) ist Host-Builtin, weil gC bewusst keine Rohzeiger und keine\n"
" * libc-Dateizugriffe kennt. Diese Quelle zeigt den shader-seitigen Teil:\n"
" *   - Kantenliste (vec4 = x1,y1,x2,y2)\n"
" *   - quadratische Bezier-Tessellation (6 Schritte wie im C-Rasterizer)\n"
" *   - Glyphen-Kontur \"A\" als Kanten, direkt in ein Bitmap gestempelt\n"
" * und ruft ausserdem die Host-Builtins fuer Farbe, Eingabe, Video,\n"
" * Formen mit Umrandung, Kamera/Zoom und Filter auf.\n"
" *\n"
" * Start:  gc --run ttf          (eingebetteter String, keine Datei noetig)\n"
" *         gc --run examples/ttf.gc\n"
" */\n"
"\n"
"uniform vec2 uRes;\n"
"uniform float uTime;\n"
"\n"
"/* TtfEdge-Ersatz: x1,y1,x2,y2 in einem vec4 */\n"
"vec4 edges[256];\n"
"int en;\n"
"\n"
"void edge(float x1, float y1, float x2, float y2) {\n"
"    edges[en] = vec4(x1, y1, x2, y2);\n"
"    en = en + 1;\n"
"}\n"
"\n"
"/* Quadratische Bezier-Kante in 6 kleine Linien segmentieren */\n"
"void quad(float sx, float sy, float cx, float cy, float ex, float ey) {\n"
"    float px = sx;\n"
"    float py = sy;\n"
"    for (int i = 1; i <= 6; i = i + 1) {\n"
"        float t = i * 0.166667;\n"
"        float it = 1.0 - t;\n"
"        float nx = it * it * sx + 2.0 * it * t * cx + t * t * ex;\n"
"        float ny = it * it * sy + 2.0 * it * t * cy + t * t * ey;\n"
"        edge(px, py, nx, ny);\n"
"        px = nx;\n"
"        py = ny;\n"
"    }\n"
"}\n"
"\n"
"/* Kontur \"A\": Geradschaften, Querbalken, oberer Bogen als Bezier */\n"
"void glyph_a(float ox, float oy, float s) {\n"
"    edge(ox, oy, ox + s * 0.5, oy - s);\n"
"    edge(ox + s * 0.5, oy - s, ox + s, oy);\n"
"    edge(ox + s * 0.22, oy - s * 0.45, ox + s * 0.78, oy - s * 0.45);\n"
"    quad(ox + s * 0.50, oy - s,\n"
"         ox + s * 0.55, oy - s * 1.08,\n"
"         ox + s * 0.62, oy - s * 0.95);\n"
"}\n"
"\n"
"void gpu_demo_ttf() {\n"
"    fill(vec4(0.08, 0.09, 0.14, 1.0));\n"
"\n"
"    /* Eingabe und HSV-Farbe */\n"
"    vec2 mp = mousepos();\n"
"    float wh = wheel();\n"
"    vec4 hcol = hsvacolor(fract(uTime * 0.10), 0.80, 0.95, 1.0);\n"
"\n"
"    /* Tessellierte Glyphen-Kanten in ein Bitmap schreiben */\n"
"    int bmp = bitmap(96, 96);\n"
"    en = 0;\n"
"    glyph_a(8.0, 84.0, 60.0);\n"
"    for (int i = 0; i < en; i = i + 1) {\n"
"        vec4 e = edges[i];\n"
"        setpixel(bmp, e.x, e.y, hcol);\n"
"    }\n"
"    blit(bmp, mp.x, mp.y);\n"
"    vec4 probe = getpixel(bmp, 5.0, 5.0);\n"
"\n"
"    /* Formen mit optionaler Umrandungsgroesse/-farbe */\n"
"    circle(mp.x, mp.y, 24.0 + wh * 8.0, hcol, 5.0,\n"
"           vec4(1.0, 1.0, 1.0, 1.0));\n"
"    rect(20.0, 20.0, 120.0, 80.0,\n"
"         vec4(0.2, 0.75, 0.35, 1.0), 6.0, vec4(1.0, 0.9, 0.2, 1.0));\n"
"    line(0.0, 0.0, mp.x, mp.y,\n"
"         vec4(0.9, 0.9, 1.0, 1.0), 3.0, vec4(1.0, 0.4, 0.2, 1.0));\n"
"    vec2 a = vec2(200.0, 260.0);\n"
"    vec2 b = vec2(260.0, 180.0);\n"
"    vec2 d = vec2(320.0, 260.0);\n"
"    triangle(a, b, d, vec4(0.6, 0.25, 0.85, 1.0), 4.0,\n"
"             vec4(1.0, 1.0, 1.0, 1.0));\n"
"    putpixel(mp.x, mp.y, hcol);\n"
"\n"
"    /* Video-Quelle und Mathe-Builtins */\n"
"    int vid = video(0);\n"
"    blit(vid, 40.0, uRes.y - 70.0);\n"
"    vec3 n = normalize(vec3(1.0, 2.0, 0.0));\n"
"    float dd = dot(n, vec3(1.0, 0.0, 0.0));\n"
"    float sa = abs(sin(uTime));\n"
"    float ca = cos(uTime);\n"
"    vec4 mixc = mix(vec4(1.0, 0.0, 0.0, 1.0),\n"
"                    vec4(0.0, 0.0, 1.0, 1.0), 0.5);\n"
"    mixc = clamp(mixc, 0.0, 1.0);\n"
"    float dm = max(1.0, wh);\n"
"\n"
"    /* Kamera/Zoom/Stift */\n"
"    camera(0.0, 0.0, 2.0);\n"
"    vec3 cp = camerapos();\n"
"    zoomat(mp.x, mp.y, 1.0);\n"
"    pen(cp.x, cp.y, 1.0);\n"
"    brush(3.0);\n"
"    point(uRes.x * 0.30, uRes.y * 0.30);\n"
"\n"
"    /* Echter TTF-Text: Host rastert DejaVu/Liberation in den Framebuffer.\n"
"     * probe/dd/sa/ca/dm/mixc belegen die weiteren Builtins ohne Ausgabe. */\n"
"    printxy(\"DejaVuSans.ttf\", 22.0, \"Das ist ein test\", 120.0, 140.0);\n"
"    note(\"ttf.gc: Kanten-Tessellation + Host-TTF-Raster\");\n"
"    ghost(0.92);\n"
"}\n"
"\n";

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <X11/keysym.h>

/* --------------------------------------------------------------- */
/* Voraussetzungen / Typen                                         */
/* --------------------------------------------------------------- */

typedef struct {
    uint32_t *pixels;
    int w;
    int h;
} Framebuffer;

/* --------------------------------------------------------------- */
/* CPU-Auslastung (Linux /proc/stat)                               */
/* --------------------------------------------------------------- */

#define MAX_CORES 32
static long long cpu_prev_idle[MAX_CORES + 1];
static long long cpu_prev_total[MAX_CORES + 1];
static int cpu_core_count = 0;

static int cpu_read_times(long long *idle, long long *total)
{
    FILE *f = fopen("/proc/stat", "r");
    if (!f) return -1;
    char line[256];
    cpu_core_count = 0;
    idle[0] = 0;
    total[0] = 0;
    while (fgets(line, sizeof(line), f)) {
        if (memcmp(line, "cpu", 3) != 0) break;
        int idx = -1;
        if (line[3] == ' ') {
            idx = 0;
        } else {
            int num;
            if (sscanf(line + 3, "%d", &num) == 1)
                idx = num + 1;
        }
        if (idx < 0 || idx > MAX_CORES) continue;
        long long user, nice, system, idle_time, iowait, irq, softirq;
        if (sscanf(line + (idx == 0 ? 5 : 6),
                   "%lld %lld %lld %lld %lld %lld %lld",
                   &user, &nice, &system, &idle_time,
                   &iowait, &irq, &softirq) != 7) continue;
        idle[idx] = idle_time + iowait;
        total[idx] = user + nice + system + idle_time + iowait + irq + softirq;
        if (idx > 0 && idx > cpu_core_count)
            cpu_core_count = idx;
    }
    fclose(f);
    return cpu_core_count + 1;
}

static void cpu_init(void)
{
    cpu_read_times(cpu_prev_idle, cpu_prev_total);
}

static float cpu_get_usage(int core)
{
    long long idle[MAX_CORES + 1];
    long long total[MAX_CORES + 1];
    int count = cpu_read_times(idle, total);
    if (count <= 0 || core < 0 || core >= count)
        return 0.0f;
    long long d_idle = idle[core] - cpu_prev_idle[core];
    long long d_total = total[core] - cpu_prev_total[core];
    cpu_prev_idle[core] = idle[core];
    cpu_prev_total[core] = total[core];
    if (d_total == 0) return 0.0f;
    return 100.0f * (1.0f - (float)d_idle / (float)d_total);
}

/* --------------------------------------------------------------- */
/* Framebuffer neu initialisieren                                  */
/* --------------------------------------------------------------- */

static int reinit_framebuffer(Framebuffer *fb,
                              Display *dpy, int scr,
                              XImage **ximg)
{
    if (fb->pixels) {
        free(fb->pixels);
        fb->pixels = NULL;
    }
    fb->pixels = (uint32_t*)calloc((size_t)fb->w * fb->h, sizeof(uint32_t));
    if (!fb->pixels) return -1;
    if (*ximg) {
        XDestroyImage(*ximg);
        *ximg = NULL;
    }
    *ximg = XCreateImage(dpy, DefaultVisual(dpy, scr),
                         24, ZPixmap, 0,
                         (char*)fb->pixels,
                         fb->w, fb->h, 32, fb->w * 4);
    return (*ximg) ? 0 : -1;
}

/* --------------------------------------------------------------- */
/* Einfache Textausgabe in Framebuffer                             */
/* --------------------------------------------------------------- */

static void draw_text_simple(Framebuffer *fb, int x, int y,
                              uint32_t color, const char *text)
{
    /* 8x12 Pixel einfache Bitmap-Schrift */
    static const unsigned char font[128 - 32][12] = {
        {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00}, /* SP */
        {0x00,0x18,0x3C,0x3C,0x3C,0x18,0x18,0x18,0x00,0x18,0x00,0x00}, /* ! */
        {0x00,0x66,0x66,0x24,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00}, /* " */
        {0x00,0x6C,0x6C,0xFE,0x6C,0x6C,0x6C,0xFE,0x6C,0x6C,0x00,0x00}, /* # */
    };
    int px = x;
    int py = y;
    for (const char *p = text; *p; p++) {
        int c = (unsigned char)*p;
        if (c == '\n') { px = x; py += 14; continue; }
        if (c < 32 || c >= 128) { px += 8; continue; }
        const unsigned char *bits = font[c - 32];
        for (int row = 0; row < 12; row++) {
            unsigned char b = bits[row];
            for (int col = 0; col < 8; col++) {
                if (b & (0x80 >> col)) {
                    int tx = px + col;
                    int ty = py + row;
                    if (tx >= 0 && tx < fb->w && ty >= 0 && ty < fb->h)
                        fb->pixels[(size_t)ty * fb->w + tx] = color;
                }
            }
        }
        px += 8;
        if (px + 8 > fb->w) { px = x; py += 14; }
    }
}
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <X11/keysym.h>


/* --------------------------------------------------------------- */
/* CPU-Auslastung (Linux /proc/stat)                               */
/* --------------------------------------------------------------- */

#define MAX_CORES 32
static long long cpu_prev_idle[MAX_CORES + 1];
static long long cpu_prev_total[MAX_CORES + 1];

/* --------------------------------------------------------------- */
/* Mehrere GPU-C Shader zum automatischen Wechseln                 */
/* --------------------------------------------------------------- */

static const char GPUC_SOURCE[] =
"/* GPU-C Quellbibliothek: alle eingebetteten Shader in einer einzigen Quelle */\n"
"uniform float width;\n"
"uniform float height;\n"
"uniform float frame;\n"
"\n"
"/* Shader 0 */\n"
"void gpu_shader_0() {\n"
"    vec2 m = mousepos();\n"
"    float z = 1.0 + wheel() * 0.1;\n"
"    for (float y = 0.0; y < height; y = y + 20.0) {\n"
"        float h = y / height;\n"
"        rect(0.0, y, width, 20.0,\n"
"             hsvacolor(0.55 + h*0.1, 0.6, 0.15 + h*0.1, 1.0));\n"
"    }\n"
"    circle(m.x, m.y, 40.0 * z,\n"
"           hsvacolor(0.12, 0.8, 0.9, 1.0), 2.5, vec4(0,0,0,1));\n"
"    ghost(0.96);\n"
"}\n"
"\n"
"/* Shader 1 */\n"
"void gpu_shader_1() {\n"
"    for (float x = 0.0; x < width; x = x + 15.0) {\n"
"        float h = x / width;\n"
"        rect(x, 0.0, 15.0, height,\n"
"             hsvacolor(h, 0.8, 0.6, 1.0));\n"
"    }\n"
"    rect(width*0.3, height*0.4, width*0.4, height*0.2,\n"
"         vec4(1,1,1,0.4), 4.0, vec4(1,1,1,1));\n"
"}\n"
"\n"
"/* Shader 2 */\n"
"void gpu_shader_2() {\n"
"    float t = frame * 0.02;\n"
"    for (float y = 30.0; y < height; y = y + 40.0) {\n"
"        for (float x = 0.0; x < width; x = x + 40.0) {\n"
"            float h = sin(x*0.01 + t) * 0.3 + 0.7;\n"
"            vec2 p = vec2(x + sin(t + y*0.05)*10.0, y);\n"
"            circle(p.x, p.y, 8.0,\n"
"                   hsvacolor(h, 0.7, 0.8, 1.0));\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Shader 3 */\n"
"void gpu_shader_3() {\n"
"    vec2 m = mousepos();\n"
"    float t = frame * 0.01;\n"
"    for (float i = 0.0; i < 60.0; i = i + 1.0) {\n"
"        float a = i * 0.15 + t;\n"
"        float r = i * 1.5;\n"
"        vec2 p = m + vec2(cos(a)*r, sin(a)*r);\n"
"        if (p.x > 0.0) {\n"
"            if (p.x < width) {\n"
"                if (p.y > 0.0) {\n"
"                    if (p.y < height)\n"
"                        circle(p.x, p.y, 2.0 + sin(i*0.2)*1.0,\n"
"                               hsvacolor(i/60.0, 0.8, 0.9, 0.8));\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"    ghost(0.92);\n"
"}\n";

#define SHADER_INTERVAL 10.0

/* --------------------------------------------------------------- */
/* Hauptprogramm — läuft endlos bis Fenster geschlossen wird      */
/* --------------------------------------------------------------- */

static const char stdlib_str[];

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "--print-stdlib") == 0) {
        fwrite(stdlib_str, 1, strlen(stdlib_str), stdout);
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "--print-gpuc") == 0) {
        fwrite(GPUC_SOURCE, 1, strlen(GPUC_SOURCE), stdout);
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "--print-ttf") == 0) {
        fwrite(ttf_str, 1, strlen(ttf_str), stdout);
        return 0;
    }

    if (argc >= 2 && strcmp(argv[1], "--assemble") == 0) {
        const char *asm_path = argc >= 3 ? argv[2] : NULL;
        const char *out_path = "gpu_kernel.bin";
        const char *assets_path = NULL;
        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "-o") == 0 && i + 1 < argc)
                out_path = argv[++i];
            else if (strcmp(argv[i], "--assets") == 0 && i + 1 < argc)
                assets_path = argv[++i];
            else {
                fprintf(stderr, "[IGA] Unbekannte Option: %s\n", argv[i]);
                return 1;
            }
        }
        if (!asm_path) {
            fprintf(stderr, "Verwendung: gpu --assemble datei.asm [-o gpu_kernel.bin] [--assets quelle.gc]\n");
            return 1;
        }
        char assembled_path[] = "/tmp/gpu_kernel_igaXXXXXX";
        int fd = mkstemp(assembled_path);
        if (fd < 0) {
            fprintf(stderr, "[IGA] Kann temporaere Ausgabedatei nicht erstellen: %s\n",
                    strerror(errno));
            return 1;
        }
        close(fd);
        if (run_iga(asm_path, assembled_path) != 0) {
            unlink(assembled_path);
            return 1;
        }
        if (assets_path && scan_incbin_directives(assets_path) != 0) {
            unlink(assembled_path);
            return 1;
        }
        int rc = write_gpu_kernel_bundle(out_path, assembled_path);
        unlink(assembled_path);
        return rc;
    }

    if (argc >= 2 && strcmp(argv[1], "--check") == 0) {
        if (argc < 3) {
            fprintf(stderr, "Verwendung: gpu --check quelle.gc\n");
            return 1;
        }
        if (scan_incbin_directives(argv[2]) != 0) return 1;
        char *source = read_entire_file(argv[2], NULL);
        if (!source) return 1;
        lex_init(&g_lex, source);
        parse_program();
        free(source);
        printf("[gc] Syntax pruefung erfolgreich: %s\n", argv[2]);
        return 0;
    }

    if (argc >= 3 && strcmp(argv[1], "-o") == 0) {
        const char *out_path = argv[2];
        const char *source_path = argc >= 4 ? argv[3] : NULL;
        const char *machine_path = NULL;
        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--machine-bin") == 0 && i + 1 < argc)
                machine_path = argv[++i];
            else {
                fprintf(stderr, "[IGA] Unbekannte Option: %s\n", argv[i]);
                return 1;
            }
        }
        if (!source_path) {
            fprintf(stderr, "Verwendung: gpu -o gpu_kernel.bin quelle.gc [--machine-bin kernel.bin]\n");
            return 1;
        }
        if (scan_incbin_directives(source_path) != 0) return 1;
        return write_gpu_kernel_bundle(out_path, machine_path);
    }

    const char *source = NULL;
    char *loaded_source = NULL;

    /* ----- 1. Modus bestimmen ----- */
    if (argc <= 1 || argv[1][0] == '\0') {
        source = GPUC_SOURCE;
        printf("[INFO] Eine zusammengefuehrte GPU-C-Quelle aktiv\n");
        printf("[INFO] Leertaste = Nächster Shader | Q/ESC = Beenden | Fenster schließen = Beenden\n");
    } else {
        FILE *f = fopen(argv[1], "rb");
        if (!f) {
            fprintf(stderr, "[FEHLER] Kann nicht öffnen: %s\n", argv[1]);
            return 1;
        }
        fseek(f, 0, SEEK_END);
        long len = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (len <= 0 || len > 1024 * 1024) {
            fclose(f);
            fprintf(stderr, "[FEHLER] Datei zu groß oder leer\n");
            return 1;
        }
        loaded_source = (char*)malloc((size_t)len + 1);
        if (!loaded_source) {
            fclose(f);
            fprintf(stderr, "[FEHLER] Kein Speicher\n");
            return 1;
        }
        if (fread(loaded_source, 1, (size_t)len, f) != (size_t)len) {
            fclose(f);
            free(loaded_source);
            fprintf(stderr, "[FEHLER] Lesefehler\n");
            return 1;
        }
        fclose(f);
        loaded_source[len] = '\0';
        source = loaded_source;
        printf("[INFO] Datei geladen: %s – Fenster schließen zum Beenden\n", argv[1]);
    }

    /* GPU-C-Quellcode inklusive Grafik- und TTF-Mathematik kompilieren.
       Das eigentliche Fontladen und Blitting ist weiterhin ein Low-Level-
       Asset-Builtin, alle Kontur-, Bezier- und Layoutfunktionen stammen
       aus den eingebetteten GPU-C-Strings. */
    size_t parsed_len = strlen(stdlib_str) + strlen(ttf_str) +
                        strlen(source) + 3;
    char *parsed_source = (char *)malloc(parsed_len);
    if (!parsed_source) {
        fprintf(stderr, "[FEHLER] Kein Speicher fuer GPU-C-Quelle\n");
        free(loaded_source);
        return 1;
    }
    snprintf(parsed_source, parsed_len, "%s\n%s\n%s",
             stdlib_str, ttf_str, source);
    lex_init(&g_lex, parsed_source);
    parse_program();
    free(parsed_source);

    /* ----- 2. X11-Fenster ----- */
    Display *dpy = XOpenDisplay(NULL);
    if (!dpy) {
        fprintf(stderr, "[FEHLER] Kein X11-Display\n");
        free(loaded_source);
        return 1;
    }
    int scr = DefaultScreen(dpy);
    Window root = DefaultRootWindow(dpy);

    Window win = XCreateSimpleWindow(dpy, root, 0, 0, 800, 600, 0, 0xFFFFFF, 0x1a1a2e);
    GC gc = XCreateGC(dpy, win, 0, NULL);

    XSizeHints hints;
    memset(&hints, 0, sizeof(hints));
    hints.flags = PMinSize;
    hints.min_width = 320;
    hints.min_height = 200;
    XSetWMNormalHints(dpy, win, &hints);

    XStoreName(dpy, win, "GPU-C Shader Host");

    Atom wm_delete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(dpy, win, &wm_delete, 1);

    XSelectInput(dpy, win, ExposureMask | KeyPressMask | StructureNotifyMask);
    XMapWindow(dpy, win);

    XEvent e;
    for (;;) {
        XNextEvent(dpy, &e);
        if (e.type == MapNotify) break;
    }

    /* ----- 3. Framebuffer ----- */
    Framebuffer fb;
    fb.w = 800;
    fb.h = 600;
    fb.pixels = NULL;
    XImage *ximg = NULL;

    if (reinit_framebuffer(&fb, dpy, scr, &ximg) != 0) {
        fprintf(stderr, "[FEHLER] Framebuffer\n");
        XFreeGC(dpy, gc);
        XCloseDisplay(dpy);
        free(loaded_source);
        return 1;
    }

    EGLDisplay egl_dpy = EGL_NO_DISPLAY;
    EGLContext egl_ctx = EGL_NO_CONTEXT;
    EGLSurface egl_surface = EGL_NO_SURFACE;
    GLuint gl_texture = 0;
    int egl_ready = 0;
    int gl_tex_w = 0, gl_tex_h = 0;
    egl_dpy = eglGetDisplay((EGLNativeDisplayType)dpy);
    if (egl_dpy != EGL_NO_DISPLAY) {
        EGLint egl_major = 0, egl_minor = 0;
        if (eglInitialize(egl_dpy, &egl_major, &egl_minor)) {
            EGLint cfg_attribs[] = {
                EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
                EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8,
                EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
                EGL_NONE
            };
            EGLConfig egl_cfg = NULL;
            EGLint cfg_count = 0;
            eglBindAPI(EGL_OPENGL_API);
            if (eglChooseConfig(egl_dpy, cfg_attribs, &egl_cfg, 1, &cfg_count) &&
                cfg_count > 0) {
                egl_surface = eglCreateWindowSurface(
                    egl_dpy, egl_cfg, (EGLNativeWindowType)win, NULL);
                egl_ctx = eglCreateContext(
                    egl_dpy, egl_cfg, EGL_NO_CONTEXT, NULL);
                if (egl_surface != EGL_NO_SURFACE &&
                    egl_ctx != EGL_NO_CONTEXT &&
                    eglMakeCurrent(egl_dpy, egl_surface, egl_surface, egl_ctx)) {
                    glDisable(GL_DEPTH_TEST);
                    glDisable(GL_LIGHTING);
                    glDisable(GL_CULL_FACE);
                    glEnable(GL_TEXTURE_2D);
                    glViewport(0, 0, fb.w, fb.h);
                    glMatrixMode(GL_PROJECTION);
                    glLoadIdentity();
                    glOrtho(0.0, 1.0, 0.0, 1.0, -1.0, 1.0);
                    glMatrixMode(GL_MODELVIEW);
                    glLoadIdentity();
                    glGenTextures(1, &gl_texture);
                    glBindTexture(GL_TEXTURE_2D, gl_texture);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
                    egl_ready = 1;
                }
            }
        }
    }

    /* ----- 4. Hauptschleife — läuft bis Fenster geschlossen wird ----- */
    struct timespec t_start, t_now;
    clock_gettime(CLOCK_MONOTONIC, &t_start);
    double elapsed = 0.0;
    int frame_count = 0;
    int running = 1;
    FnDef *gpu_frame = NULL;
    for (int i = 0; i < nfns; i++) {
        if (strcmp(fns[i].name, "gpu_morph_animation") == 0) {
            gpu_frame = &fns[i];
            break;
        }
    }
    if (!gpu_frame) {
        for (int i = 0; i < nfns; i++) {
            if (strcmp(fns[i].name, "gpu_shader_0") == 0) {
                gpu_frame = &fns[i];
                break;
            }
        }
    }

    while (running) {
        /* Ereignisse verarbeiten */
        while (XPending(dpy)) {
            XNextEvent(dpy, &e);
            switch (e.type) {
            case ClientMessage:
                if ((Atom)e.xclient.data.l[0] == wm_delete) {
                    running = 0; /* Fenster geschlossen → beenden */
                }
                break;
            case KeyPress: {
                KeySym ks = XLookupKeysym(&e.xkey, 0);
                if (ks == XK_q || ks == XK_Escape) {
                    running = 0;
                }
                break;
            }
            case ConfigureNotify:
                if (e.xconfigure.width != fb.w || e.xconfigure.height != fb.h) {
                    fb.w = e.xconfigure.width;
                    fb.h = e.xconfigure.height;
                    reinit_framebuffer(&fb, dpy, scr, &ximg);
                }
                break;
            }
        }
        if (!running) break;

        /* Zeit messen */
        clock_gettime(CLOCK_MONOTONIC, &t_now);
        elapsed = (t_now.tv_sec - t_start.tv_sec) +
                  (t_now.tv_nsec - t_start.tv_nsec) * 1e-9;

        frame_count++;

        /* Automatischer Shader-Wechsel */
        /* Framebuffer löschen */
        memset(fb.pixels, 0, (size_t)fb.w * fb.h * sizeof(uint32_t));
        g_fb = fb.pixels;
        g_fbw = fb.w;
        g_fbh = fb.h;
        g_host_time = (float)elapsed;
        host_reset_globals();

        GlobalDef *width_def = global_find("width");
        GlobalDef *height_def = global_find("height");
        GlobalDef *frame_def = global_find("frame");
        GlobalDef *time_def = global_find("uTime");
        if (width_def) gvals[width_def->slot] = v_float((float)fb.w);
        if (height_def) gvals[height_def->slot] = v_float((float)fb.h);
        if (frame_def) gvals[frame_def->slot] = v_float((float)frame_count);
        if (time_def) gvals[time_def->slot] = v_float(g_host_time);

        ntext = 0;
        if (gpu_frame) call_user(gpu_frame, NULL, 0);
        text_flush();

        if (egl_ready) {
            glViewport(0, 0, fb.w, fb.h);
            glBindTexture(GL_TEXTURE_2D, gl_texture);
            if (gl_tex_w != fb.w || gl_tex_h != fb.h) {
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, fb.w, fb.h, 0,
                             GL_BGRA, GL_UNSIGNED_BYTE, fb.pixels);
                gl_tex_w = fb.w;
                gl_tex_h = fb.h;
            } else {
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, fb.w, fb.h,
                                GL_BGRA, GL_UNSIGNED_BYTE, fb.pixels);
            }
            glBegin(GL_QUADS);
            glTexCoord2f(0.0f, 1.0f); glVertex2f(0.0f, 0.0f);
            glTexCoord2f(1.0f, 1.0f); glVertex2f(1.0f, 0.0f);
            glTexCoord2f(1.0f, 0.0f); glVertex2f(1.0f, 1.0f);
            glTexCoord2f(0.0f, 0.0f); glVertex2f(0.0f, 1.0f);
            glEnd();
            eglSwapBuffers(egl_dpy, egl_surface);
        } else {
            XPutImage(dpy, win, gc, ximg, 0, 0, 0, 0, fb.w, fb.h);
        }
    }

    /* Aufräumen */
    if (egl_ready) {
        if (gl_texture) glDeleteTextures(1, &gl_texture);
        eglMakeCurrent(egl_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        if (egl_ctx != EGL_NO_CONTEXT)
            eglDestroyContext(egl_dpy, egl_ctx);
        if (egl_surface != EGL_NO_SURFACE)
            eglDestroySurface(egl_dpy, egl_surface);
        eglTerminate(egl_dpy);
    }
    if (ximg) XDestroyImage(ximg);
    if (fb.pixels) free(fb.pixels);
    XFreeGC(dpy, gc);
    XDestroyWindow(dpy, win);
    XCloseDisplay(dpy);
    free(loaded_source);

    printf("[INFO] Programm beendet\n");
    return 0;
}


