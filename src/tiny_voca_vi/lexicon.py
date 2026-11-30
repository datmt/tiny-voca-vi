"""Spoken forms for abbreviations, currencies, units and common English words.

Single source of truth. After editing, run `python scripts/sync_g2p_lexicon.py` to regenerate the blocks
in web/g2p.js and web/g2p.ts. Values must be Vietnamese syllables the G2P can pronounce (tests enforce it).
"""


def _pairs(text: str) -> dict[str, str]:
    out = {}
    for part in text.replace("\n", ";").split(";"):
        if part.strip():
            k, v = part.split("=")
            assert k.strip() not in out, f"duplicate {k}"
            out[k.strip()] = v.strip()
    return out


CURRENCY = _pairs("""
USD=đô la Mỹ; EUR=ơ rô; GBP=bảng Anh; JPY=yên Nhật; CNY=nhân dân tệ; RMB=nhân dân tệ; KRW=uôn; THB=bạt Thái
AUD=đô la Úc; CAD=đô la Ca na đa; SGD=đô la Sinh ga po; HKD=đô la Hồng Kông; TWD=đô la Đài Loan; NZD=đô la Niu Di lân
CHF=phờ răng Thụy Sĩ; INR=ru pi; RUB=rúp; LAK=kíp Lào; KHR=riên; MYR=rinh gít; IDR=ru pi a; PHP=pê sô
VND=đồng; VNĐ=đồng; BTC=bít coi; ETH=ê thơ
""")

SYMBOL_CURRENCY = _pairs("$=đô la; €=ơ rô; £=bảng Anh; ¥=yên; ₫=đồng; ₩=uôn; ฿=bạt")

# Case-sensitive; only read as units after a number or after a slash.
UNITS = _pairs("""
km/h=ki lô mét trên giờ; kmh=ki lô mét trên giờ; km²=ki lô mét vuông; km2=ki lô mét vuông; m²=mét vuông; m2=mét vuông; cm²=xen ti mét vuông; cm2=xen ti mét vuông
m³=mét khối; m3=mét khối; cm³=xen ti mét khối; cm3=xen ti mét khối; km=ki lô mét; m=mét; dm=đề xi mét; cm=xen ti mét; mm=mi li mét; nm=na nô mét
kg=ki lô gam; g=gam; mg=mi li gam; l=lít; ml=mi li lít; mL=mi li lít; ha=héc ta; s=giây; h=giờ
°C=độ xê; °F=độ ép; ºC=độ xê; °=độ
kW=ki lô oát; MW=mê ga oát; GW=gi ga oát; kWh=ki lô oát giờ; MWh=mê ga oát giờ; W=oát; V=vôn; Hz=héc; kHz=ki lô héc; MHz=mê ga héc; GHz=gi ga héc
KB=ki lô bai; MB=mê ga bai; GB=gi ga bai; TB=tê ra bai; Mbps=mê ga bít trên giây; Gbps=gi ga bít trên giây; kcal=ki lô ca lo; cal=ca lo
oz=ao xơ; lb=pao; lbs=pao; ft=phít; mph=dặm trên giờ
""")

# Vietnamese nouns that may follow a slash ("đồng/lượng", "USD/thùng").
PER_WORDS = ["lượng", "chỉ", "thùng", "giờ", "phút", "giây", "ngày", "tuần", "tháng", "quý", "năm", "người",
             "lít", "tấn", "tạ", "kg", "cổ phiếu", "suất", "căn", "lần", "học sinh", "đêm", "vé", "chiếc"]

# Case-sensitive abbreviations.
ABBREV = _pairs("""
TP=thành phố; Tp=thành phố; TPHCM=thành phố Hồ Chí Minh; HCM=Hồ Chí Minh; HN=Hà Nội; VN=Việt Nam; TW=trung ương; TƯ=trung ương
UBND=ủy ban nhân dân; HĐND=hội đồng nhân dân; MTTQ=mặt trận tổ quốc; UBTVQH=ủy ban thường vụ quốc hội; CSGT=cảnh sát giao thông; PCCC=phòng cháy chữa cháy; CHXHCN=cộng hòa xã hội chủ nghĩa
GS=giáo sư; PGS=phó giáo sư; TS=tiến sĩ; ThS=thạc sĩ; BS=bác sĩ; KTS=kiến trúc sư; LS=luật sư; NSND=nghệ sĩ nhân dân; NSƯT=nghệ sĩ ưu tú; ĐBQH=đại biểu quốc hội
BHXH=bảo hiểm xã hội; BHYT=bảo hiểm y tế; BHTN=bảo hiểm thất nghiệp; GTGT=giá trị gia tăng; TNCN=thu nhập cá nhân; TNHH=trách nhiệm hữu hạn; CTCP=công ty cổ phần; DN=doanh nghiệp; HTX=hợp tác xã; BĐS=bất động sản; NHNN=ngân hàng nhà nước; TTCK=thị trường chứng khoán; KCN=khu công nghiệp
THPT=trung học phổ thông; THCS=trung học cơ sở; ĐH=đại học; CĐ=cao đẳng; CLB=câu lạc bộ; HLV=huấn luyện viên; HCV=huy chương vàng; HCB=huy chương bạc; HCĐ=huy chương đồng; SVĐ=sân vận động; ĐT=điện thoại; SĐT=số điện thoại; CMND=chứng minh nhân dân; CCCD=căn cước công dân; GPLX=giấy phép lái xe; KTX=ký túc xá
GD=giáo dục; BV=bệnh viện; ATTP=an toàn thực phẩm; ATGT=an toàn giao thông; QL=quốc lộ; TNGT=tai nạn giao thông; NXB=nhà xuất bản; BTV=biên tập viên; PV=phóng viên; MC=em xi; NLĐ=người lao động
AI=ây ai; IT=ai ti; CEO=xi i âu; CFO=xi ép âu; GDP=gi đi pi; GNP=gi en pi; CPI=xi pi ai; FDI=ép đi ai; ODA=âu đi ây; IPO=ai pi âu; ETF=i ti ép; FED=phét; Fed=phét; IMF=ai em ép; WB=ngân hàng thế giới; WTO=đáp liu ti âu; WHO=đáp liu ếch âu; UN=liên hợp quốc; EU=i iu; US=iu ét; USA=iu ét ây; UK=iu cây; UAE=iu ây i; UAV=iu ây vi
NATO=na tô; ASEAN=a xê an; UNESCO=u nét cô; UNICEF=iu ni xép; FIFA=phi pha; UEFA=u ê pha; AFF=ây ép ép; AFC=ây ép xi; VAR=va; NASA=na xa; OPEC=ô pếch; APEC=a péc; CIA=xi ai ây; FBI=ép bi ai; PR=pi a; VIP=víp; SMS=ét em ét; PIN=pin; SIM=xim; ATM=ây ti em; OTP=âu ti pi; QR=quy rờ; GPS=gi pi ét; USB=iu ét bi; PC=pi xi; TV=ti vi; LED=lét; CPU=xi pi iu; GPU=gi pi iu; RAM=ram; URL=iu a eo; PDF=pi đi ép; CD=xi đi; DVD=đi vi đi; ID=ai đi; TOEIC=tô ích; VAT=vát; ISO=i sô; DNA=đi en ây; ADN=a đê en; HIV=hát i vê; AIDS=ết; COVID=cô vít; Covid=cô vít; VTV=vê tê vê; VOV=vê ô vê; KOL=cây âu eo; ESG=i ét gi; SUV=ét iu vi; 
HOSE=hô xê; SJC=ét gi xi; PNJ=pi en gi; DOJI=đô gi; VIB=vê i bê; FPT=ép pê tê; HSBC=hát ét bê xê
km=ki lô mét; kg=ki lô gam; cm=xen ti mét; mm=mi li mét; ml=mi li lít; kWh=ki lô oát giờ
""")

# Stress marks (optional, otherwise guessed): ' main stress, - secondary, ` inserted weak vowel.
# Common English words (lower-case lookup). None may be a valid Vietnamese syllable.
ENGLISH = _pairs("""
ounce=ao xơ; ounces=ao xơ; pound=pao; pounds=pao; inch=in; inches=in; feet=phít; foot=phít; mile=mai; miles=mai; gallon=ga lông; barrel=ba reo; yard=da; euro=ơ rô; euros=ơ rô; dollar=đô la; dollars=đô la; cent=xen; cents=xen; yen=yên; won=uôn; bitcoin=bít coi; bitcoins=bít coi; ethereum=ê thơ ri âm; crypto=cờ ríp tô; blockchain=bờ lóc chen; token=tô cần
online=on lai; offline=óp lai; website=oép sai; web=oép; wifi=oai phai; gmail=gi meo; clip=cờ líp; livestream=lai sờ trim; stream=sờ trim; podcast=pót cát; blog=bờ lóc; smartphone=sờ mát phôn; laptop=láp tóp; computer=com piu tơ; tablet=táp lét; chip=chíp; robot=rô bốt; app=áp; software=sóp oe; server=sơ vơ; cloud=cờ lao; data=đa ta; startup=sờ tát ấp; marketing='ma két tinh; sale=seo; sales=seo; shop=sóp; shopping=sóp ping; show=sâu; showroom=sâu rum; studio=sờ tu đi ô; casino=ca 'xi nô; resort=ri 'sót; homestay=hôm sờ tây; hotel=hô 'teo; tour=tua; visa=vi da; taxi=tắc xi; container=công ten nơ; logistics=lô gít tích; golf=gôn; tennis=ten nít; marathon=ma ra tông; game=gêm; games=gêm; gamer=gêm mơ; fan=phan; fans=phan; hot=hót; trend=tren; style=sờ tai; stress=sờ trét; vaccine=vắc xin; virus=vi rút; vitamin=vi ta min; protein=pờ rô tê in; calo=ca lo; cafe=cà phê; pizza=pi da; hamburger=hăm bơ gơ; cocktail=cốc teo; album=an bum; radio=ra đi ô; list=lít; top=tóp; file=phai; link=linh; click=cờ lích; chat=chát; check=chéc; test=tét; team=tim; leader=li đơ; manager='me ni gờ; deadline=đét lai; meeting=mít tinh; okay=âu 'kê; ok=âu 'kê; mr=mít tơ; mrs=mít xít; dr=đốc tơ; mc=mác; st=xanh; hello=hê lô; bye=bai; photo=phô tô; photocopy=phô tô cóp pi
facebook=phây búc; google=gu gồ; youtube=diu túp; tiktok=tích tóc; zalo=da lô; twitter=tuýt tơ; instagram=in sờ ta gam; microsoft=mai cờ rô sóp; apple=áp pồ; iphone='ai -phôn; ipad=ai pát; android=an đờ roi; samsung=sam sung; windows=uyn đâu; tesla=tét la; amazon=a ma dôn; netflix=nét phờ lích; chatgpt=chát gi pi ti; messenger='mét sen gơ; telegram=te lê gam; shopee=sóp pi; grab=gờ ráp; honda=hon đa; toyota=tô ô ta; vinfast=vin phát; vingroup=vin gờ rúp; vietcombank=việt com banh; techcombank=tếch com banh
singapore=sinh ga po; malaysia=ma lai xi a; indonesia=in đô nê xi a; campuchia=cam pu chia; philippines=phi líp pin; australia=ô xờ trây li a; canada=ca na đa; brazil=bờ ra xin; argentina=ác hen ti na; ukraine=u cờ rai na; israel=ít xa ra en; iran=i ran; washington='oa sinh tơn; london=luân đôn; paris=pa ri; tokyo=tô ki ô; new=niu; york=óc; trump=trăm; donald=đô nan; biden=bai đừn; schwarzenegger='soát dơ ne gơ; putin=pu tin
josé=hô xê; video=vi đê ô; videos=vi đê ô; internet=in tơ nét; email=i meo; emails=i meo; ebook=i búc; tech=tếch; dont=đôn; cant=can; isnt=i dần; doesnt=đa dần; didnt=đít đần; wont=uôn
hanoi=hà nội; vietnam=việt nam; saigon=sài gòn; danang=đà nẵng; asean=a xê an; daniel=đa ni en; charles=sác lơ; jean=dăng; jacques=dắc; louis=lu i; henri=hăng ri; oscar=ốt ca; québec=quê béc; quebec=quê béc; roma=rô ma; berlin=béc lin; korea=kô rê a
deepseek=đíp xích; openai=âu pần ây ai; gemini=gem mi nai; nvidia=en vi đi a; huawei=hoa uây; xiaomi=sao mi; spacex=sờ pết ích; covid=cô vít; spotify=sờ po ti phai; whatsapp=oát áp; linkedin=linh đin; shein=si in; temu=te mu; lazada=la da đa; vnindex=vê en in đếch; ronaldo=rô nan đô; messi=mét xi; mbappe=báp pê; mbappé=báp pê; neymar=nây ma
""")

# old loanwords that Vietnamese speakers read with even syllables (no stress marks)
NO_STRESS = "dollar dollars euro euros calo taxi virus vitamin vaccine robot radio container ounce ounces album visa pizza canada iran".split()

# three-letter words allowed as one half of a compound (gamebox); other halves need four letters
SHORT_PARTS = "air app bit box car day eye fan hot job key net pay sea sky sun tax top way web".split()

# Vietnamese letter names, used to spell unknown all-caps abbreviations.
LETTERS = _pairs("""
a=a; b=bê; c=xê; d=đê; đ=đê; e=e; f=ép; g=giê; h=hát; i=i; j=gi; k=ca; l=lờ; m=mờ; n=nờ; o=ô; p=pê; q=quy; r=rờ; s=ét; t=tê; u=u; ư=ư; v=vê; w=vê kép; x=ích; y=i; z=dét; ă=á; â=ớ; ê=ê; ô=ô; ơ=ơ
""")

# Tone-stripped Vietnamese syllable shape (shared with JS). Used to tell words (TIN, PIN) from abbreviations (USD).
SYLLABLE_RE = (
    "^(?:ngh|ng|nh|ch|tr|th|ph|kh|gh|gi|qu|[bcdđghklmnprstvx])?"
    "(?:(?:uyê|iê|yê|ươ|uô|oa|oă|oe|uâ|uê|uơ|uy|[aăâeêioôơuưy])(?:ng|nh|ch|[mnptc])?"
    "|iêu|yêu|ươi|ươu|uôi|oai|oay|oao|oeo|uây|uya|uyu|ai|ay|ây|oi|ôi|ơi|ui|ưi|ao|au|âu|eo|êu|iu|ưu|ia|ua|ưa|uê|uơ|oo(?:ng|c))$"
)

# ---- generic foreign-word reader (syllable splitter) tables
F_VOWELS = _pairs("""
a=a; ă=ă; â=â; e=ê; ê=ê; i=i; o=ô; ô=ô; ơ=ơ; u=u; ư=ư; y=i
ai=ai; ay=ai; au=au; aw=o; ao=ao; aa=a; ei=ây; ey=ây; ee=i; eu=êu; ew=iu; oi=ôi; oy=ôi; oo=u; ou=u; ow=âu; ui=ui; uu=u; ii=i; ie=i; ea=i
""")
# vowel spelling when a consonant closes the syllable
F_CLOSED = _pairs("ê=e")
# consonant spelling units (longest first) -> Vietnamese onset
F_ONSET = _pairs("""
tch=ch; sch=s; tsch=ch; gi=d; ch=ch; sh=s; th=th; ph=ph; kh=kh; gh=gh; ng=ng; nh=nh; tr=tr; ck=k; qu=qu; wh=w; zh=d; dh=đ; bh=b; rh=r; ts=x; tz=x; cz=x; sz=x
b=b; c=k; ç=x; d=đ; đ=đ; f=ph; g=g; h=h; j=d; k=k; l=l; m=m; n=n; p=p; q=k; r=r; s=s; t=t; v=v; w=w; x=x; y=y; z=d
""")
# the same units closing a syllable (missing = silent)
F_CODA = _pairs("""
m=m; n=n; ng=ng; nh=nh; p=p; b=p; f=p; v=p; ph=p; bh=p; t=t; d=t; đ=t; dh=t; s=t; z=t; th=t; sh=t; ch=t; tch=t; sch=t; tsch=t; ts=t; tz=t; cz=t; sz=t; zh=t; j=t; ç=t; gi=t
c=c; k=c; ck=c; g=c; gh=c; kh=c; q=c; x=c; l=n; r=c
""")
# unstressed final -e is silent after these English-looking endings
F_SILENT_E = "(?:c|g|v|ll|tl|ak|it|id|in|il|ir|ur|ar|iz|as|am|yp|at)e$"
