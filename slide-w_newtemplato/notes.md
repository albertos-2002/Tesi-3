SLIDE 02 ------------------------------------------

In questo lavoro ci proponiano di utilizzare dati provenienti da Quantum Espresso, un programma di simulazione per dinamica molecolare che rispetta la meccanica quantistica, per addestrare un potenziale interatomico tramite machine learning, con lo scopo di ridurre drasticamente i tempi necessari per una simulazione

Come materiale da simulare si è usata la tantala, materiale di attuale interesse per la costruzione di interferometri

In particolare come descrittore per il materiale utilizzeremo SOAP e come ML potential un GAP

SLIDE 03 ------------------------------------------

SOAP := smooth overlap of atomic positions

il processo di SOAP ci permette di descrivere un materiale in modo che essa sia indipendente dal sistema di riferimento che viene adottato

- generazione mappa di densità

partiamo suddividendo la struttura in gruppi basati sul numero atomico e per ognuno di questi applicheremo la stessa procedura
**scegliamo un atomo come centro**, fissiamo un raggio di cut off, ovvero un limite superiore all'interazione a distanza e associamo agli atomi presenti all interno di questo raggio un picco gaussiano come descritto in eq1, 
in questo modo passiamo da una descrizione discreta ad una descrizione continua
questo processo viene ripetuto per ogni atomo presente nel gruppo, associando in questo modo ad ognuno di esse una descrizione continua del suo immediato intorno
soap è infatti un descrittore locale

importante è notare che ci siamo resi invarianti per traslazioni del sistema in quanto stiamo adoperando solo posizioni relative

si procede poi a sommare le varie singole mappe per z fissato, in questo modo rendiamo la descrizione indipendente per scambio di atomi uguali - sempre all interno del raggio di cut-off

nella figura possiamo vedere nel pannello a sinistra una rappresentazione del primo step, mentre nel pannello di destra vedimo il risultato della somma finale

il parametro sigma è di fondamentale importanza per controllare la sensibilità alle perturbazioni del descrittore
infatti un sigma piccolo rende la mappa particolarmente sensibile anche alla minima perturbazione mentre un sigma eccessivamente grande porta a non sentire differenze anche per movimenti dell'ordine della grandezza di un atomo


SLIDE 04 ------------------------------------------

- espansione funzioni base

si procede adesso ad espandere rispetto ad una base di funzioni, nel nostro caso radiali e armoniche sferiche
quello che vogliamo è estrarre i coefficienti, in modo da poter descrivere una continua e complessa struttura tridimensionale con un semplice vettore numerico

abbiamo in questo modo semplificato la descrizione del nostro ambiente, non ci resta adesso che renderlo invariante per rotazioni

- calcolo power specturm

questo ci permette di introdurre l'invarianza per rotazione (derivante dalla rappresentazione unitaria tramite matrici di rotazione sotto descrizione del gruppo so3 che ponno mi aiuti) 
andiamo a calcolarlo per ogni coppia di z presente indipendentemente dall ordine in cui viene preso
nel caso siano presenti diversi z questo ci permette inoltre di introdurre "delle correlazioni" che tengono traccia delle posizioni relative

nel nostro caso otteniamo alla fine tre power spectrum che verranno concatenati tra loro

il riusltato è che ogni singolo atomo del nostro sistema possiede adesso una descrizione locale del suo ambiente circostante, invariante per simmetrie fisiche e che tiene conto della presenza e disposizone delle varie specie chimiche presenti

SLIDE 05 ------------------------------------------

il potenziale che abbiamo utilizzato è un gap (gaussian approximation potential) che si basa sulla tecnica della gpr (gaussian process regression)

l'ipotesi fondamentale di questo metodo prevede di poter scomporre l'energia totale di una configurazione nella somma di energie dei singoli costituenti


SLIDE 06 ------------------------------------------

questa tecnica è una tipologia di regressione non parametrica (non assumiamo forme funzionali a priori)
quello che vogliamo fare è utilizzare una serie di coppie di dati, di tipo configurazione energia per predirre il valore di energia in una configurazione nuova

descriviamo adesso il processo nel modo più semplice possibile

partendo dai dati a nostra disposizione possiamo addizionare un punto (configurazione) il cui valore di energia non è noto, utilizzare la funzione di kernel, che descrive quanto due ambienti siano tra loro simili per generare le correlazioni
estraiamo infine la miglior stima del valore predetto

SLIDE 07 ------------------------------------------

applicando questo al contesto del materiale in esame, il descrittore soap e l'energia determinate da QE svolgono il ruolo di coppia di dati

fissata una particolare configurazione (f), l'energia di ogni singolo atomo (E_i) è data in eq7 da una serie di coefficienti 
(chiamati i pesi del modello) 
che vengono determinati durante  l'addestramento
che vengono scalati dalla funzione di kernerl che si occupa di confrontare l'abiente dell atomo (i) con tutti quelli visti nella fase di training (m) 

i dati di quantum Espresso vengono utilizzati come vincoli - nella fase di addestramento - per determinare i pesi del modello

da questo poi viene ricostruita l'energia del frame intero

SLIDE 08 ------------------------------------------

presentiamo adesso tre tecniche di simulazione - la prima testa e ognuna delle successive viene introdotta per tentare di risolvere i proplemi che si riscontrano nei risultati 
spiegheremo di volta in volta il motivo della loro introduzione e le problematiche emerse

la prima tipologia è un simulazione nve, dove vengono conservati il numero di particelle, il volume e l'energia
questa prima simulazione serve come test di base per verificare i risultati prodotti dal potenziale

SLIDE 09 ------------------------------------------

questa seconda tecnica ha ancora come base una nve a cui però viene addizionato il potenziale di ziegler-biersak-littmark per gestire le interazioni a corto raggio

si tratta fondamentalmente di un potenziale repulsivo di tipo coulombiano a cui viene applicata una funzione di schermatura - detta funzione di schermatura universale - che rappresenta appunto la schermatura prodotta dalla nuvola elettronica
questa è data da misure empiriche e viene adattata alla grandezza degli atomi in esame
per la nosta implementazione abbiamo aggiunto una funzione di smoothing allo scopo di eliminare le discontinuità oltre che per settare i valori in cui il potenziale assume il massimo e dove si azzera

SLIDE 10 ------------------------------------------

la simulazione di tipo monte carlo con algoritmo di metropoli passa da una classica dinamica molecolare all'esplorazione dello spaizio delle configurazioni del sistema (3n)
in questo spazio sono ovviamente inclusi anche i risultati di una dinamica molecolare

ad ogni configurazione associamo una probabilità che il sistema si trovi in essa tramite la distribuzione di boltzmann
generiamo un nuovo stato tramite una perturbazione del precedente (muoviamo uno o più atomi)
calcoliamo la variazione energetica
e definiamo la probabilità di accettazione

si genera infine un numero casuale - se questo è minore della probabilità di accettazione del nuovo stato accettiamo la configurazione e passiamo a questa, altrimenti rimaniamo in quella attuale e procediamo con una nuova perturabazione


SLIDE 11 ------------------------------------------

per la parte computazione abbiamo utilizzato python, in particolare ci siamo affidati a tre librerie, ase per la gestione della struttura del matriale da simulare e per fare da intermediario comune tra le restanti librerie e quantum espresso
dscribe è stato usato per il test del metodo soap
quippy per l'addestramento del potenziale

SLIDE 12 ------------------------------------------

in questa slide possiamo vedere uno dei frame di simulazione prodotti da quantum espresso e il risultato del kernel utilizzato nella fase di addestrmento del potenziale sulla prima parte della dinamica moelcolare da cui abbiamo estratto il frame.

SLIDE 13 ------------------------------------------

abbiamo suddiviso i dati di dinamica molecolare in due parti - una utilizzata per il training e una per la verifica preliminare del potenziale

possiamo in questa slide osservare un parity plot sia per le energie che per le forze

notiamo che i dati di training portano ad un ottimo accordo mentre per il set di test possiamo notare una lieve discrepanza per quanto riguarda le energia 
le forze risultano in buon accordo in entrambi i casi

vogliamo far notare che non abbiamo potuto addestrare un potenziale particolarmente descrittivo, per ragioni di tipo computazionale abbiamo limitato sia la risoluzione delle funzioni di base con cui descriviamo gli ambienti, sia il numero di punti nelle operazioni di training
questo limita molto il range dove il potentiale da risultati fisici e presumiamo sia la principale causa di problemi


SLIDE 14 ------------------------------------------

notiamo immediatamente che i valori di energia e temperatura di questa simulazione riportano quello che viene definito un blow up


SLIDE 15 ------------------------------------------

l'indagine sulle possibile cause di questo comportamento ci porta ad analizzare la relazione tra i valori di distanza dei primi vicini e delle forze associate

possiano notare che nei dati di training (basso) i valori di distanza non scendo mai oltre il limite inferiore di attorno agli 1.5 angstrom e anche il comportamento delle forze è compatibile con le aspative 

i risultati di dinamica molecolare invece presentano valori di distanza tra i primi vicini che scendo anche al disotto del valore precedente
questo porta ad avere configurazioni che non sono presenti nella fase di training (che il potenziale non ha mai visto) e a produrre risultati non fisici come possiano notare anche dal grafico delle forze

SLIDE 16 ------------------------------------------

possiamo vedere immediatamente che la correzione non ha portato ad una soluzione del problema visto in precedenza
le problematiche relative alle distanze sono ancora presenti
dai grafici notiamo come il potenziale repulsivo svolga in modo adeguato il suo compito ma questo non basta a correggere il potenziale gap
anzi è possibile che si verifichi una overcorrection dove con un effetto a catena le correzione che generano forze enormi allo step successivo facciano avvicinare gli atomi generando altre forze enormi fino ad un tipping point che rende tutto incotrollabile 

per i limiti sui raggi che abbiamo menzionato in precedenza, come limite esterno si è deciso di adottare 1.5 angstom in quanto le zone superiori a questo valore sono quelle sulle quali il potenziale è stato addestrato e non vogliamo modificare i risultati di questo

SLIDE 17 ------------------------------------------

possiamo vedere come la simulazione di montecarlo porti finalmente a risultati che siano compatibili con le aspettative, sia la variazione di energia che di forza rimane contenuta

SLIDE 18 ------------------------------------------

i valori di distanza tra i primi vicini rispecchiano quelli visti durante la fase di training - questo per costruzione
le forze sono ben distribuite con picchi in prossimità di distanze minori

CONCLUSIONI ---------------------------------------

possiamo simulare si 
con tanti problemi che emergono 

fondamentale è l'addestramento del potenziale

APPENDICI (dimensione ps) -------------------------

se consideri un solo Z gli l a disposizione sono l_max +1 (parti da zero)
gli n stanno su una matrice -> consideriamo coppie
data la simmetria consideri una triangolare e per gli elementi unici
sommi con gauss

se consideri che ci possono essere più specie diverse (S in numero) hai a disposizione S volte il power spectrum dove hai lo stesso z e poi hai un numero pari al triangolo superiore meno la diagonale di elementi con z diversi questi hanno n^2 elementi dato che non si ha simmetriz per lo z diverso (z è un prodotto è quindi simmetrico)

dato che per ognuno di questi n ci sono gli l di prima
dopo un po di algebra trovi il risultato finale

NOTE AGGIUNTIVE -----------------------------------

DFT = density functional theory
usa una mappa di densità elettronica tridimensionale invece di risolvere per intero l'equazione di schrodinger

accuratezza := low variance

precisione := x_2 = x_1 + dx

---------------------------------------------------
