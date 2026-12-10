#include "mecab.h"
#include "text2mecab.h"
#include <array>
#include <cstdio>
#include <cstring>
#include <cstdint>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <sys/stat.h>
#endif
#include <memory>
#include <deque>
#include <sstream>
#include <utility>
#include <string>
#include <vector>
#include <unordered_map>
#include <cstddef>
#include "njd/njd.h"
#include "jpcommon/jpcommon.h"
#include "njd2jpcommon/njd2jpcommon.h"
#include "mecab2njd/mecab2njd.h"
#include "njd_set_pronunciation/njd_set_pronunciation.h"
#include "njd_set_digit/njd_set_digit.h"
#include "njd_set_accent_phrase/njd_set_accent_phrase.h"
#include "njd_set_accent_type/njd_set_accent_type.h"
#include "njd_set_unvoiced_vowel/njd_set_unvoiced_vowel.h"
#include "njd_set_long_vowel/njd_set_long_vowel.h"

static bool hex(const char *s, size_t n) {
    if (!s && n) return false;
    for (size_t i=0; i<n; ++i) if (std::printf("%02x", static_cast<unsigned char>(s[i])) < 0) return false;
    return true;
}


static int graph(mecab_t *tagger, const char *normalized) {
    std::unique_ptr<mecab_lattice_t,decltype(&mecab_lattice_destroy)>
        lattice(mecab_lattice_new(),mecab_lattice_destroy);
    if (!lattice) return 10;
    mecab_lattice_set_request_type(lattice.get(),MECAB_NBEST);
    if (!Mecab_parse_lattice_with_numeral_boundaries(tagger,lattice.get(),normalized)) return 11;
    const char *sentence=mecab_lattice_get_sentence(lattice.get());
    const size_t len=mecab_lattice_get_size(lattice.get());
    if(!sentence) return 12;
    auto *bos=mecab_lattice_get_bos_node(lattice.get());
    if(!bos) return 13;
    std::vector<const mecab_node_t*> nodes{bos};
    std::unordered_map<const mecab_node_t*, size_t> lookup{{bos,0}};
    for (size_t pos=0;pos<=len;++pos) {
        for (const auto *n=mecab_lattice_get_begin_nodes(lattice.get(),pos); n; n=n->bnext) {
            if(!lookup.emplace(n,nodes.size()).second || nodes.size()>=100000) return 14;
            nodes.push_back(n);
        }
    }
    auto sb=reinterpret_cast<uintptr_t>(sentence);
    std::printf("S\t"); if(!hex(sentence,len))return 8; std::puts("");
    for(size_t i=0;i<nodes.size();++i) {
        auto *n=nodes[i]; auto p=reinterpret_cast<uintptr_t>(n->surface);
        std::ptrdiff_t off=(p>=sb && p-sb<=len)?static_cast<std::ptrdiff_t>(p-sb):-1;
        if(off>=0 && static_cast<size_t>(off)+n->length>len) off=-1;
        std::printf("G\t%zu\t%u\t%td\t%u\t%d\t%ld\t%u\t%u\t%u\t%u\t",i,unsigned(n->stat),off,unsigned(n->length),int(n->wcost),n->cost,unsigned(n->posid),unsigned(n->lcAttr),unsigned(n->rcAttr),unsigned(n->dictionary_index));
        if(!hex(n->surface,n->length))return 8; std::printf("\t");
        if(n->feature && !hex(n->feature,std::strlen(n->feature)))return 8; std::puts("");
    }
    size_t edges=0;
    for(size_t i=0;i<nodes.size();++i) {
        for(auto *e=nodes[i]->rpath;e;e=e->rnext) {
            auto j=lookup.find(e->rnode);
            if(j==lookup.end() || ++edges>1000000)return 15;
            std::printf("E\t%zu\t%zu\t%d\n",i,j->second,e->cost);
        }
    }
    for(auto *n=bos;n;n=n->next) {
        auto j=lookup.find(n);
        if(j==lookup.end())return 16;
        std::printf("B\t%zu\n",j->second);
    }
    return 0;
}


// Minimal native NJD control. The pinned Python frontend's extra linguistic rules
// are intentionally not part of this diagnostic mode.

static void apply_accent_subset(NJD &njd, bool shared_rules) {
    auto same=[](const char *a,const char *b){return a && std::strcmp(a,b)==0;};
    for(auto *n=njd.head;n&&n->next;n=n->next) {
        auto *next=n->next;
        const char *pos=NJDNode_get_pos(n);
        const char *group=NJDNode_get_pos_group1(n);
        const char *form=NJDNode_get_cform(n);
        if((same(group,u8"\u30b5\u5909\u63a5\u7d9a")||same(group,u8"\u683c\u52a9\u8a5e")||same(group,u8"\u63a5\u7d9a\u52a9\u8a5e")
            ||(same(pos,u8"\u540d\u8a5e")&&same(group,u8"\u4e00\u822c"))||same(pos,u8"\u526f\u8a5e"))
            && same(NJDNode_get_ctype(next),u8"\u30b5\u5909\u30fb\u30b9\u30eb")) {
            NJDNode_set_chain_flag(next,1);
        }

        const char *next_pos=NJDNode_get_pos(next);

        // The pinned frontend resolves these chains before NJD computes accents.
        const char *next_orig=NJDNode_get_orig(next);
        if(shared_rules && same(pos,u8"\u5f62\u5bb9\u8a5e") &&
            (same(next_orig,u8"\u306a\u308b") || same(next_orig,u8"\u3059\u308b"))) {
            NJDNode_set_chain_flag(next,1);
        }
        if(shared_rules && same(pos,u8"\u52d5\u8a5e") && same(next_pos,u8"\u52d5\u8a5e")) {
            NJDNode_set_chain_rule(next,NJDNode_get_acc(next)!=0?"C1":"C4");
        }
        auto *after=next->next;
        if(same(pos,u8"\u52d5\u8a5e")&&same(form,u8"\u672a\u7136\u30a6\u63a5\u7d9a")&&same(next_pos,u8"\u52a9\u52d5\u8a5e")
            &&same(NJDNode_get_orig(next),u8"\u3046")) {
            const bool flat=NJDNode_get_acc(n)==0 && after && after->next &&
                same(NJDNode_get_string(after),u8"\u3068") &&
                (same(NJDNode_get_orig(after->next),u8"\u3059\u308b")||same(NJDNode_get_orig(after->next),u8"\u601d\u3046"));
            if(!flat) NJDNode_set_chain_rule(next,u8"\u52d5\u8a5e%F4@0/\u7279\u6b8a\u52a9\u52d5\u8a5e%F2@0");
        }
        auto suffix=[](const std::string &str,const char *end){
            const auto len=std::strlen(end);
            return len<=str.size() && str.compare(str.size()-len,len,end)==0;
        };
        auto *numerator=next->next;
        const std::string surface=NJDNode_get_string(n);
        if(numerator && same(NJDNode_get_string(next),u8"\u306e") &&
            same(NJDNode_get_pos_group1(numerator),u8"\u6570") && suffix(surface,u8"\u5206")) {
            std::string pron=NJDNode_get_pron(n);
            std::string read=NJDNode_get_read(n);
            if(suffix(pron,u8"\u30d5\u30f3")||suffix(pron,u8"\u30d7\u30f3")) {
                const auto len=std::strlen(u8"\u30d5\u30f3");
                if(read.size()>=len) read.replace(read.size()-len,len,u8"\u30d6\u30f3");
                pron.replace(pron.size()-len,len,u8"\u30d6\u30f3");
            } else if(suffix(pron,u8"\u30d6")) {
                read+=u8"\u30f3";pron+=u8"\u30f3";
            }
            NJDNode_set_read(n,read.c_str());
            NJDNode_set_pron(n,pron.c_str());
            const std::string nonmora[]={u8"\u30e3",u8"\u30e5",u8"\u30e7",u8"\u30a1",u8"\u30a3",u8"\u30a5",u8"\u30a7",u8"\u30a9",u8"\u2019"};
            int count=0;
            for(size_t j=0;j<pron.size();) {
                size_t k=j+1;
                while(k<pron.size()&&(static_cast<unsigned char>(pron[k])&0xc0)==0x80)++k;
                const auto ch=pron.substr(j,k-j);
                bool omit=false;
                for(const auto &ignore:nonmora) if(ch==ignore){omit=true;break;}
                if(!omit) ++count;
                j=k;
            }
            NJDNode_set_mora_size(n,count);
            if(same(NJDNode_get_string(n),u8"\u5206") && n->prev && same(NJDNode_get_pos_group1(n->prev),u8"\u6570"))
                NJDNode_set_chain_rule(n,"F5");
            else NJDNode_set_acc(n,0);
            NJDNode_set_chain_flag(next,1);
            NJDNode_set_chain_flag(numerator,1);
            NJDNode_set_chain_rule(numerator,"C1");
        }
        const auto mora=NJDNode_get_mora_size(n);
        if(mora>1 && NJDNode_get_acc(n)==mora && (same(form,u8"\u9023\u7528\u5f62")||same(form,u8"\u9023\u7528\u30bf\u63a5\u7d9a")
            ||same(form,u8"\u9023\u7528\u30b4\u30b6\u30a4\u63a5\u7d9a")||same(form,u8"\u9023\u7528\u30c6\u63a5\u7d9a"))) {
            NJDNode_set_acc(n,mora-1);
        }
    }
}



// Optional pinned after-chaining rule, for the acoustic path only.
static void modify_acc_after_chaining(NJD &njd) {
    auto same=[](const char *a,const char *b){return a && std::strcmp(a,b)==0;};
    auto *head=njd.head;
    int acc=0,phase_len=0;
    bool past=false;
    for(auto *n=njd.head;n;n=n->next){
        if(NJDNode_get_chain_flag(n)<=0){
            head=n;acc=NJDNode_get_acc(n);phase_len=0;past=false;
        }
        if(!acc)continue;
        const int mora=NJDNode_get_mora_size(n);
        if(!past){
            phase_len+=mora;
            if(acc<=mora)past=true;
            else acc-=mora;
            continue;
        }
        const auto *type=NJDNode_get_ctype(n);
        const auto *orig=NJDNode_get_orig(n);
        if(same(type,u8"\u7279\u6b8a\u30fb\u30de\u30b9"))
            NJDNode_set_acc(head,phase_len+(same(NJDNode_get_cform(n),u8"\u672a\u7136\u5f62")?2:1));
        else if(same(type,u8"\u7279\u6b8a\u30fb\u30ca\u30a4")) NJDNode_set_acc(head,phase_len);
        else if(same(orig,u8"\u308c\u308b")||same(orig,u8"\u3089\u308c\u308b")||same(orig,u8"\u3059\u304e\u308b")||same(orig,u8"\u305b\u308b")||same(orig,u8"\u3055\u305b\u308b"))
            NJDNode_set_acc(head,phase_len+NJDNode_get_acc(n));
        else {past=false;acc=0;}
        phase_len+=mora;
    }
}


// Aivis 1.3.1 moves a nucleus off a special mora and off quasi-special
// morae at a C3 boundary. Work on UTF-8 scalars; small kana and devoicing
// markers occupy no mora position.
static void retreat_accent_nucleus(NJD &njd) {
    auto *head=njd.head;
    int remaining=0;
    const std::string small_kana=u8"ャュョァィゥェォヮ";
    const std::string a_row=u8"アカサタナハマヤラワガザダバパァャ";
    for(auto *node=njd.head;node;node=node->next) {
        if(NJDNode_get_chain_flag(node)<=0) {
            head=node;
            remaining=NJDNode_get_acc(node);
        }
        if(remaining<=0) continue;
        const int length=NJDNode_get_mora_size(node);
        if(remaining>length) {
            remaining-=length;
            continue;
        }
        const std::string pron=NJDNode_get_pron(node);
        std::vector<std::string> kana;
        std::vector<std::string> moras;
        for(size_t i=0;i<pron.size();) {
            size_t end=i+1;
            while(end<pron.size() && (static_cast<unsigned char>(pron[end])&0xc0)==0x80) ++end;
            const auto ch=pron.substr(i,end-i);
            i=end;
            if(ch==u8"’") continue;
            kana.push_back(ch);
            if(small_kana.find(ch)==std::string::npos) moras.push_back(ch);
        }
        if(!moras.empty()) {
            const auto &nucleus=moras[remaining<=static_cast<int>(moras.size())?remaining-1:0];
            const bool special=nucleus==u8"ー" || nucleus==u8"ッ" || nucleus==u8"ン";
            const bool c3_boundary=remaining==length && node->next &&
                NJDNode_get_chain_flag(node->next)==1 &&
                std::strcmp(NJDNode_get_chain_rule(node->next),"C3")==0;
            const bool vowel_pair=moras.size()>=2 && nucleus==u8"イ" &&
                a_row.find(kana[kana.size()-2])!=std::string::npos;
            const bool devoiced=pron.size()>=3 && pron.compare(pron.size()-3,3,u8"’")==0;
            if(special || (c3_boundary && (vowel_pair || devoiced)))
                NJDNode_set_acc(head,NJDNode_get_acc(head)-1);
        }
        remaining=0;
    }
}

// Restore the part of speech and accent of unknown Katakana words which
// njd_set_pronunciation temporarily marks as fillers.
static void restore_unknown_katakana(NJD &njd, const std::vector<char*> &rows) {
    using Pos = std::array<std::string, 4>;
    std::unordered_map<std::string, std::deque<Pos>> unknown_pos;
    for (const char *row : rows) {
        std::vector<std::string> columns;
        std::istringstream csv(row);
        for (std::string column; std::getline(csv,column,',');) {
            columns.push_back(std::move(column));
        }
        if (columns.size() >= 5 && columns.size() < 12) {
            unknown_pos[columns[0]].push_back({columns[1],columns[2],columns[3],columns[4]});
        }
    }
    for (auto *node=njd.head; node; node=node->next) {
        if (std::strcmp(NJDNode_get_pos(node),u8"フィラー") != 0) continue;
        const std::string surface=NJDNode_get_string(node);
        auto it=unknown_pos.find(surface);
        if (it==unknown_pos.end() || surface.empty() || surface.size()%3!=0) continue;
        bool katakana=true;
        for (size_t i=0; i<surface.size(); i+=3) {
            const auto letter=surface.substr(i,3);
            if (!(letter>=u8"ァ" && letter<=u8"ヴ") && letter!=u8"ー" &&
                letter!=u8"ヽ" && letter!=u8"ヾ") {
                katakana=false;
                break;
            }
        }
        if (!katakana) continue;
        const auto &pos=it->second.front();
        NJDNode_set_pos(node,pos[0].c_str());
        NJDNode_set_pos_group1(node,pos[1].c_str());
        NJDNode_set_pos_group2(node,pos[2].c_str());
        NJDNode_set_pos_group3(node,pos[3].c_str());
        it->second.pop_front();
        if (it->second.empty()) unknown_pos.erase(it);

        const std::string pron=NJDNode_get_pron(node);
        const std::string attached=u8"ャュョァィゥェォ";
        std::vector<std::string> moras;
        for (size_t start=0; start<pron.size();) {
            size_t end=start+1;
            while (end<pron.size() && (static_cast<unsigned char>(pron[end])&0xc0)==0x80) ++end;
            const auto letter=pron.substr(start,end-start);
            if (!moras.empty() && letter.size()==3 && attached.find(letter)!=std::string::npos) {
                moras.back()+=letter;
            } else {
                moras.push_back(letter);
            }
            start=end;
        }
        size_t nucleus=moras.size()>3 ? moras.size()-3 : 0;
        while (nucleus>0 &&
            (moras[nucleus]==u8"ー" || moras[nucleus]==u8"ン" || moras[nucleus]==u8"ッ")) {
            --nucleus;
        }
        NJDNode_set_acc(node,static_cast<int>(nucleus+1));
    }
}

static void split_filler_phrases(NJD &njd) {
    for (auto *node=njd.head; node; node=node->next) {
        if (std::strcmp(NJDNode_get_pos(node),u8"フィラー") != 0) continue;
        NJDNode_set_chain_flag(node,0);
        if (node->next && std::strcmp(NJDNode_get_pos(node->next),u8"名詞")==0) {
            NJDNode_set_chain_flag(node->next,0);
        }
    }
}

static int njd_from_features(char *input, size_t size, bool accent_subset,
                             bool labels_only, bool acoustic_post, bool shared_rules) {
    if (std::memchr(input, 0, size)) return 2;
    std::vector<char*> rows;
    size_t start=0;
    for(size_t i=0;i<size;++i) {
        if(input[i]=='\r') return 2;
        if(input[i]=='\n') {
            if(i<=start || rows.size()>=4096) return 2;
            input[i]=0;
            rows.push_back(input+start);
            start=i+1;
        }
    }
    if(start!=size) return 2;
    if(rows.empty()) return 0;
    NJD njd;
    NJD_initialize(&njd);
    mecab2njd(&njd,rows.data(),static_cast<int>(rows.size()));
    njd_set_pronunciation(&njd);
    if(shared_rules) restore_unknown_katakana(njd,rows);
    if(accent_subset) apply_accent_subset(njd,shared_rules);
    if(shared_rules) split_filler_phrases(njd);
    njd_set_digit(&njd);
    njd_set_accent_phrase(&njd);
    njd_set_accent_type(&njd);
    njd_set_unvoiced_vowel(&njd);
    njd_set_long_vowel(&njd);

    if(shared_rules) retreat_accent_nucleus(njd);
    if(acoustic_post) modify_acc_after_chaining(njd);
    if(labels_only) {
        JPCommon jp;
        JPCommon_initialize(&jp);
        njd2jpcommon(&jp,&njd);
        JPCommon_make_label(&jp);
        const int count=JPCommon_get_label_size(&jp);
        auto list=JPCommon_get_label_feature(&jp);
        if(count<0 || (count>0 && !list)) {
            JPCommon_clear(&jp);NJD_refresh(&njd);return 19;
        }
        for(int i=0;i<count;++i){
            if(!list[i] || std::strchr(list[i],'\n')) {
                JPCommon_clear(&jp);NJD_refresh(&njd);return 19;
            }
            std::puts(list[i]);
        }
        JPCommon_clear(&jp);
        NJD_refresh(&njd);
        return std::ferror(stdout)?8:0;
    }
    for(auto *n=njd.head;n;n=n->next) {
        bool first=true;
        for(const char *field:{NJDNode_get_string(n),NJDNode_get_read(n),NJDNode_get_pron(n)}) {
            if(!first) std::putchar('\t');
            first=false;
            if(field) hex(field,std::strlen(field));
        }
        std::printf("\t%d\t%d\t%d",NJDNode_get_acc(n),NJDNode_get_mora_size(n),NJDNode_get_chain_flag(n));
        if(acoustic_post) {
            for(const char *field:{NJDNode_get_pos(n),NJDNode_get_pos_group1(n),
                                   NJDNode_get_pos_group2(n),NJDNode_get_pos_group3(n)}) {
                std::putchar('\t');
                if(field) hex(field,std::strlen(field));
            }
        }
        std::putchar('\n');
    }
    NJD_refresh(&njd);
    return std::ferror(stdout)?8:0;
}


static int njd_control(bool accent_subset, bool labels_only=false, bool acoustic_post=false,
                       bool shared_rules=false) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    std::array<char, 65536> input{};
    const auto size = std::fread(input.data(), 1, input.size(), stdin);
    if (size >= input.size() || std::ferror(stdin)) return 2;
    return njd_from_features(input.data(), size, accent_subset, labels_only, acoustic_post, shared_rules);
}

static int acoustic_worker(mecab_t *tagger) {
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 ||
        _setmode(_fileno(stdout), _O_BINARY) == -1) return 2;
#endif
    if (std::puts("aivis-lattice-1") < 0 || std::fflush(stdout) != 0) return 8;
    for (;;) {
        std::array<unsigned char, 5> header{};
        const size_t read = std::fread(header.data(), 1, header.size(), stdin);
        if (read == 0 && std::feof(stdin)) return 0;
        if (read != header.size()) return 2;
        const auto operation = header[0];
        const size_t size = size_t(header[1]) | (size_t(header[2]) << 8) |
                            (size_t(header[3]) << 16) | (size_t(header[4]) << 24);
        if (operation < 1 || operation > 5 || size >= 65536 || (operation == 1 && size > 4096))
            return 2;
        std::array<char, 65536> input;
        if (std::fread(input.data(), 1, size, stdin) != size) return 2;
        input[size] = 0;
        int status = 2;
        if (operation != 1) {
            const bool shared = operation >= 4;
            const bool labels = operation == 3 || operation == 5;
            status = njd_from_features(input.data(), size, true, labels, true, shared);
        } else if (!std::memchr(input.data(), 0, size)) {
            std::array<char, 16384> normalized{};
            status = text2mecab(normalized.data(), normalized.size(), input.data()) != 0
                ? 4 : graph(tagger, normalized.data());
        }
        if (std::printf("!%d\n", status) < 0 || std::fflush(stdout) != 0) return 8;
    }
}

static bool dictionaries_match(mecab_t *tagger, const std::string &users) {
    const auto *info=mecab_dictionary_info(tagger);
    if (!info || info->type!=MECAB_SYS_DIC) return false;
    info=info->next;
    if (!users.empty()) {
        size_t start=0;
        for (;;) {
            const auto comma=users.find(',',start);
            const auto end=comma==std::string::npos?users.size():comma;
            if (end==start || !info || info->type!=MECAB_USR_DIC || !info->filename ||
                users.compare(start,end-start,info->filename)!=0) return false;
            info=info->next;
            if (comma==std::string::npos) break;
            start=comma+1;
        }
    }
    return info==nullptr;
}

// The caller owns the private working directory and keeps its namespace stable.
static constexpr size_t max_user_csv=1024*1024;
static constexpr size_t max_user_csv_line=4096;

static bool absolute_system_dir(const char *arg) {
#ifdef _WIN32
    const std::string path(arg);
    auto sep=[](char c){return c=='\\' || c=='/';};
    auto drive_root=[&](size_t i){
        return path.size()>=i+3 && path[i+1]==':' && sep(path[i+2]) &&
               ((path[i]>='A' && path[i]<='Z') || (path[i]>='a' && path[i]<='z'));
    };
    if (drive_root(0)) return true;
    if (path.size()<3 || !sep(path[0]) || !sep(path[1])) return false;
    size_t server=2;
    if (path.size()>=4 && path[2]=='?' && sep(path[3])) {
        if (drive_root(4)) return true;
        if (path.compare(4,4,"UNC\\")!=0) return false;
        server=8;
    }
    const auto end=path.find_first_of("\\/",server);
    return end!=std::string::npos && end>server && end+1<path.size() &&
           !sep(path[end+1]) && path.compare(server,end-server,".")!=0 &&
           path.compare(server,end-server,"?")!=0;
#else
    return arg[0]=='/';
#endif
}

static bool regular_stage_file(const char *path) {
#ifdef _WIN32
    const auto attrs=GetFileAttributesA(path); // Only fixed, relative ASCII names.
    return attrs!=INVALID_FILE_ATTRIBUTES &&
        !(attrs&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT|FILE_ATTRIBUTE_DEVICE));
#else
    struct stat info{};
    return lstat(path,&info)==0 && S_ISREG(info.st_mode);
#endif
}

static bool valid_user_csv_utf8(const std::string &s) {
    for (size_t i=0;i<s.size();) {
        const auto lead=static_cast<unsigned char>(s[i++]);
        if (lead<0x80) continue;
        if (lead<0xc2 || lead>0xf4) return false;
        const size_t more=lead<0xe0?1:lead<0xf0?2:3;
        if (s.size()-i<more) return false;
        const auto next=static_cast<unsigned char>(s[i]);
        if ((lead==0xe0 && next<0xa0) || (lead==0xed && next>=0xa0) ||
            (lead==0xf0 && next<0x90) || (lead==0xf4 && next>=0x90)) return false;
        for (size_t j=0;j<more;++j)
            if ((static_cast<unsigned char>(s[i++])&0xc0)!=0x80) return false;
    }
    return true;
}

static bool csv_uint(const std::string &s,unsigned limit,unsigned &value) {
    value=0;
    if (s.empty()) return false;
    for (char c:s) {
        if (c<'0' || c>'9' || value>(limit-unsigned(c-'0'))/10) return false;
        value=value*10+unsigned(c-'0');
    }
    return true;
}

static bool valid_user_csv_row(const std::string &row) {
    if (row.empty() || row.size()>max_user_csv_line) return false;
    for (unsigned char c:row) if (c<0x20 || c==0x7f || c=='"') return false;
    std::array<std::string,15> fields;
    size_t at=0;
    for (size_t i=0;i<fields.size();++i) {
        const auto comma=row.find(',',at);
        if ((comma==std::string::npos)!=(i+1==fields.size())) return false;
        fields[i]=row.substr(at,comma==std::string::npos?comma:comma-at);
        if (fields[i].find_first_not_of(' ')==std::string::npos) return false;
        at=comma==std::string::npos?row.size():comma+1;
    }
    unsigned number, left, right;
    if (!csv_uint(fields[1],65535,left) || !csv_uint(fields[2],65535,right) || left!=right) return false;
    const bool negative=fields[3][0]=='-';
    if (!csv_uint(fields[3].substr(negative?1:0),negative?32768:32767,number)) return false;
    const auto &accent=fields[13];
    const auto count_components=[](const std::string &field) -> size_t {
        size_t count=0;
        for (size_t begin=0;;) {
            const auto colon=field.find(':',begin);
            const auto part=field.substr(begin,colon==std::string::npos?colon:colon-begin);
            if (part.find_first_not_of(' ')==std::string::npos) return 0;
            ++count;
            if (colon==std::string::npos) return count;
            begin=colon+1;
        }
    };
    const size_t components=count_components(accent);
    if (!components || count_components(fields[10])!=components ||
        count_components(fields[11])!=components || count_components(fields[12])!=components) return false;
    at=0;
    for (;;) {
        const auto colon=accent.find(':',at);
        const auto pair=accent.substr(at,colon==std::string::npos?colon:colon-at);
        const auto slash=pair.find('/');
        unsigned a,m;
        if (slash==std::string::npos || !csv_uint(pair.substr(0,slash),32767,a) ||
            !csv_uint(pair.substr(slash+1),32767,m) || !m || a>m) return false;
        if (colon==std::string::npos) return true;
        at=colon+1;
    }
}

static bool count_user_csv_rows(size_t &rows) {
    if (!regular_stage_file("input.csv")) return false;
    std::unique_ptr<std::FILE,decltype(&std::fclose)> in(std::fopen("input.csv","rb"),std::fclose);
    if (!in) return false;
    std::string bytes(max_user_csv+1,'\0');
    const auto size=std::fread(&bytes[0],1,bytes.size(),in.get());
    if (std::ferror(in.get()) || size>max_user_csv) return false;
    bytes.resize(size);
    if (bytes.compare(0,3,"\xef\xbb\xbf")==0 || !valid_user_csv_utf8(bytes)) return false;
    rows=0;
    for (size_t at=0;at<size;) {
        const auto lf=bytes.find('\n',at);
        size_t end=lf==std::string::npos?size:lf;
        if (lf!=std::string::npos && end>at && bytes[end-1]=='\r') --end;
        if (end-at>max_user_csv_line || !valid_user_csv_row(bytes.substr(at,end-at))) return false;
        ++rows;
        at=lf==std::string::npos?size:lf+1;
    }
    return rows!=0;
}

static int compile_user_dictionary(char *system) {
    size_t rows=0;
    if (!absolute_system_dir(system) || !count_user_csv_rows(rows)) {
        std::fputs("expected an absolute system directory and valid staged input.csv\n",stderr);
        return 2;
    }
#ifdef _WIN32
    const bool made=CreateDirectoryW(L"compiled",nullptr)!=0;
#else
    const bool made=mkdir("compiled",0700)==0;
#endif
    if (!made) {
        std::fputs("cannot exclusively create compiled directory\n",stderr);
        return 21;
    }

    // This uses the public compiler API, not a reconstruction of Python's argv.
    // Relative ASCII filenames resolve in the caller-supplied native working directory.
    std::vector<char> system_arg(system,system+std::strlen(system)+1);
    char program[]="mecab-dict-index", d[]="-d", f[]="-f", t[]="-t";
    char from[]="utf-8", to[]="utf-8";
    char u[]="-u", output[]="compiled/personal.dic", input[]="input.csv";
    char *args[]={program,d,system_arg.data(),f,from,t,to,u,output,input,nullptr};
    const int status=mecab_dict_index(10,args);
    if (status!=0) return status;

    // A compiler success is insufficient: it can silently skip input entries.
    char dic[]="compiled/personal.dic";
    if (!regular_stage_file(dic)) return 22;
    {
        std::unique_ptr<std::FILE,decltype(&std::fclose)> out(std::fopen(dic,"rb"),std::fclose);
        if (!out || std::fgetc(out.get())==EOF) return 22;
    }
    char probe[]="open_jtalk", r[]="-r", dd[]="-d", uu[]="-u";
#ifdef _WIN32
    char nul[]="NUL";
#else
    char nul[]="/dev/null";
#endif
    char *load_args[]={probe,r,nul,dd,system,uu,dic,nullptr};
    std::unique_ptr<mecab_t,decltype(&mecab_destroy)> tag(mecab_new(7,load_args),mecab_destroy);
    const auto *info=tag?mecab_dictionary_info(tag.get()):nullptr;
    const auto *personal=info?info->next:nullptr;
    if (!info || info->type!=MECAB_SYS_DIC || !personal || personal->type!=MECAB_USR_DIC ||
        personal->next || personal->size!=rows) {
        std::fputs("compiled personal dictionary did not load with the expected entry count\n",stderr);
        return 23;
    }
    return std::printf("\nUSER_DIC_ENTRIES\t%u\n",personal->size)<0 || std::fflush(stdout)!=0?8:0;
}

static int run_probe(int argc, char **argv) {
    if (argc>=3 && std::strcmp(argv[2],"--compile-user-dic")==0)
        return argc==3?compile_user_dictionary(argv[1]):2;
    if(argc==2 && std::strcmp(argv[1],"--njd-control")==0) return njd_control(false);
    if(argc==2 && std::strcmp(argv[1],"--njd-accent-subset")==0) return njd_control(true);
    if(argc==2 && std::strcmp(argv[1],"--njd-labels")==0) return njd_control(true,true);
    if(argc==2 && std::strcmp(argv[1],"--njd-acoustic-labels")==0) return njd_control(true,true,true);
    if(argc==2 && std::strcmp(argv[1],"--njd-acoustic-pos")==0) return njd_control(true,false,true);
    if(argc==2 && std::strcmp(argv[1],"--njd-shared-acoustic-labels")==0)
        return njd_control(true,true,true,true);
    if(argc==2 && std::strcmp(argv[1],"--njd-shared-acoustic-pos")==0)
        return njd_control(true,false,true,true);
    if (argc<2 || !argv[1][0]) return 2;
    enum class Mode { NBest, Graph, Check, Worker };
    Mode mode=Mode::NBest;
    bool mode_set=false;
    char *users=nullptr;
    for (int i=2;i<argc;++i) {
        if (std::strcmp(argv[i],"-u")==0) {
            if (users || ++i==argc || !argv[i][0] || std::strchr(argv[i],'"')) return 2;
            users=argv[i];
        } else {
            if (mode_set) return 2;
            if (std::strcmp(argv[i],"--graph")==0) mode=Mode::Graph;
            else if (std::strcmp(argv[i],"--nbest")==0) mode=Mode::NBest;
            else if (std::strcmp(argv[i],"--check-dictionaries")==0) mode=Mode::Check;
            else if (std::strcmp(argv[i],"--acoustic-worker")==0) mode=Mode::Worker;
            else return 2;
            mode_set=true;
        }
    }
    char program[]="open_jtalk";
    char d[]="-d";
    char r[]="-r";
#ifdef _WIN32
    char nul[]="NUL";
#else
    char nul[]="/dev/null";
#endif
    char u[]="-u";
    std::vector<char*> args{program,r,nul,d,argv[1]};
    if (users) {args.push_back(u);args.push_back(users);}
    std::unique_ptr<mecab_t,decltype(&mecab_destroy)> tag(mecab_new(static_cast<int>(args.size()),args.data()),mecab_destroy);
    if (!tag) {std::fputs("cannot open configured MeCab dictionary\n",stderr);return 3;}
    if (!dictionaries_match(tag.get(),users?users:"")) {
        std::fputs("loaded MeCab dictionaries do not match the requested list\n",stderr);
        return 20;
    }
    if (mode==Mode::Check) return 0;
    if (mode==Mode::Worker) return acoustic_worker(tag.get());
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    std::array<char, 16384> input{};
    auto input_size=std::fread(input.data(),1,input.size(),stdin);
    if(input_size>=input.size() || std::memchr(input.data(),0,input_size) || std::ferror(stdin))return 2;
    std::array<char, 16384> normalized{};
    if (text2mecab(normalized.data(),normalized.size(),input.data())!=0) return 4;
    if(mode==Mode::Graph) return graph(tag.get(),normalized.data());
    const size_t size=std::strlen(normalized.data());
    std::printf("S\t"); if(!hex(normalized.data(),size))return 8; std::puts("");
    if (!mecab_nbest_init2(tag.get(),normalized.data(),size)) return 5;
    for (int p=0;p<8;++p) {
        const mecab_node_t* node=mecab_nbest_next_tonode(tag.get());
        if(!node) break;
        long cumulative=0;
        std::puts("P");
        for(;node;node=node->next) {
            if(node->stat != MECAB_BOS_NODE) {
                const mecab_path_t *chosen=nullptr;
                for(auto *link=node->lpath; link; link=link->lnext)
                    if(link->lnode==node->prev){chosen=link;break;}
                if(!chosen) return 6;
                cumulative+=chosen->cost;
            }
            if(node->stat==MECAB_BOS_NODE || node->stat==MECAB_EOS_NODE || node->stat==MECAB_EON_NODE) continue;
                        const auto ptr=reinterpret_cast<uintptr_t>(node->surface);
            const auto begin=reinterpret_cast<uintptr_t>(normalized.data());
            const ptrdiff_t off=(ptr>=begin && ptr-begin<=size)?static_cast<ptrdiff_t>(ptr-begin):-1;
            if((off>=0 && static_cast<size_t>(off)+node->length>size) || !node->feature) return 7;
            std::printf("N\t%td\t%u\t%u\t",off,node->length,node->stat);
            if(!hex(node->surface,node->length))return 8;
            std::printf("\t");
            if(!hex(node->feature,std::strlen(node->feature)))return 8;
            std::puts("");
        }
        std::printf("C\t%ld\n",cumulative);
    }
    return 0;
}

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
    std::vector<std::vector<char>> utf8_args(argc);
    for (int i=0;i<argc;++i) {
        const int size=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,argv[i],-1,
                                           nullptr,0,nullptr,nullptr);
        auto &arg=utf8_args[i];
        if (size>0) {
            arg.resize(size);
            if (WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,argv[i],-1,
                                    arg.data(),size,nullptr,nullptr)==size) continue;
        }
        std::fprintf(stderr,"cannot convert argument %d to UTF-8\n",i);
        return 2;
    }

    std::vector<char*> args;
    args.reserve(utf8_args.size()+1);
    for (auto &arg:utf8_args) args.push_back(arg.data());
    args.push_back(nullptr);
    return run_probe(argc,args.data());
}
#else
int main(int argc, char **argv) {
    return run_probe(argc,argv);
}
#endif
