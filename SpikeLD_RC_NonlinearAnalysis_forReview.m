%% Reservoir Computing using Spiking-LD experiment code
% N.P. Diamantopoulos, Device Technology Labs, NTT, Inc., Japan
% Response fidelity and nonlinear transformation (Fig. 3a,b)
% last update: 2026-Dec-14
% -------------------------------------------------------------------------
clear; tic; clc; close all; rng(101);
fprintf('----------------------------------------------\n');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

plot_on         = 1;                % {0:OFF,1:ON} summary plot
par.Task        = 'TwoMoons';
par.Ib_range    = [4 4.2 4.4 8 0]; % [mA] 0 denotes the MZM reference
par.Rs          = 100;              % [GBaud]
par.Vpp         = 1.10;             % [Vpp] acquisition filename
par.RCroff      = 0.1;
par.nSamp       = 8;                % [Sa/sym]
par.RClen       = 2;                % [symbols]
par.AWG_Rsampl  = 130;              % [GSa/s]
par.DSO_Rsampl  = 160e9;            % [Sa/s]
par.Mask_len    = 64;
par.pausetime   = 2;                % [ns] guard interval
par.lags        = -5:20;            % [symbols] two input samples per lag
par.Nstates     = 2000;             % selected states per complete block
par.Kfold       = 5;
par.lambda      = 10.^(-6:1);
par.seed        = 101;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% Set folders
script_folder   = fileparts(mfilename('fullpath'));
metadata_folder = fullfile(script_folder,'TwoMoons_metadata');
results_folder  = fullfile(script_folder,'TwoMoons_results');
assert(isfolder(metadata_folder),'Missing input folder: %s',metadata_folder);
if ~isfolder(results_folder)
    mkdir(results_folder);
end

%% Load the original Two-Moons sequence, common mask and synchronization
rs = par.Rs;
n = par.Mask_len;
ns = par.nSamp;
g = round(par.pausetime * rs);
S = load(fullfile(metadata_folder,'twomoons_dataset.mat'),'TrainData','TestData');
A = load(fullfile(metadata_folder,sprintf('Mask_%dnodes.mat',n)),'Mask_save');
B = load(fullfile(metadata_folder,sprintf('Sync_%.1fGBd.mat',rs)),'Sync_save','SyncMeta');
X0 = [S.TrainData,S.TestData];
assert(isequal(size(X0),[2 10000]) && isequal(size(A.Mask_save),[n 2]),...
    'Check the original Two-Moons sequence and projection mask.');
X0 = X0 - mean(X0,'all');
X0 = X0 / max(abs(X0),[],'all');
U = A.Mask_save * X0;
U = U - mean(U,'all');
U = U / max(abs(U),[],'all');

sm = B.SyncMeta;
assert(numel(B.Sync_save) == sm.SyncRep * sm.SyncLen * sm.Sync_nSamp,'Invalid sync length.');
dummy = sm.SyncDummySym * sm.Sync_nSamp;
prefix = [zeros(dummy,1); sm.Sync_Ampl * B.Sync_save(:); zeros(g,1)];
preLen = ns * (numel(B.Sync_save) + g + min(dummy,32));
par.nSamp_AWG = par.AWG_Rsampl / rs;
par.DummyLen = 0;
hTxfilter = rcosdesign(par.RCroff,par.RClen,ns,'sqrt');

%% Use complete acquisition blocks only (exclude the padded final block)
nb = floor(0.60 * (2^19 / par.AWG_Rsampl) / ((n + g) / rs));
N = floor(size(U,2) / nb);
M = (n + g) * nb;
positions = reshape((1:n).' + (0:nb-1) * (n + g),[],1);
Regime = {'Chaotic';'Strong spiking';'Weak spiking';'PPR-DML';'MZM'};
nr = numel(Regime);
start_frame = zeros(N,nr);
tag = cell(1,nr);
for j = 1:nr
    tag{j} = sprintf('%.1fGBd_%.1fmA_%.2fVpp_%dnodes',rs,par.Ib_range(j),par.Vpp,n);
    C = load(fullfile(metadata_folder,['StartFrame_',tag{j},'.mat']),'start_frame_save');
    start_frame(:,j) = C.start_frame_save(1:N);
end
assert(all(start_frame(:) >= 1 & start_frame(:) == round(start_frame(:))),'Invalid start-frame metadata.');
X = zeros(N * par.Nstates,2 * numel(par.lags));
Y = zeros(N * par.Nstates,nr);
signalPower = nan(N,nr);
noisePower = nan(N,nr);
[pTx,qTx] = rat(2 * rs / par.AWG_Rsampl,1e-10);
[pRx,qRx] = rat(ns * rs / (par.DSO_Rsampl / 1e9),1e-10);

for b = 1:N
    fprintf('DSO block %d/%d\n',b,N);
    ii_end = b * nb;
    block = U(:,ii_end-nb+1:ii_end);
    TxModSym = reshape([block; zeros(g,nb)],[],1);
    TxModSym = TxModSym - mean(TxModSym);
    TxModSym = TxModSym / max(abs(TxModSym));
    TxSym0 = [prefix; TxModSym];
    % Preserve the original AWG filter-crop convention.
    while true
        while true
            TxSym = [TxSym0; mean(TxSym0) * ones(par.DummyLen,1)];
            Nsampl_tmp = numel(TxSym) * par.nSamp_AWG;
            if floor(Nsampl_tmp) == Nsampl_tmp
                break
            end
            par.DummyLen = par.DummyLen + 1;
            assert(par.DummyLen <= 5e4,'Cannot reconstruct AWG pattern length.');
        end
        par.TxSymAvePow = mean(abs(TxSym).^2,1);
        TxSampl = upfirdn(TxSym,hTxfilter,par.nSamp,1);
        ss = par.RClen * par.nSamp / 2;
        ee = ss + numel(TxSym) * par.nSamp - 1;
        TxSampl = TxSampl(ss:ee);
        TxSampl = TxSampl - mean(TxSampl);
        if par.nSamp_AWG ~= par.nSamp
            TxSampl = resample(TxSampl,par.AWG_Rsampl * 10,par.nSamp * rs * 10);
        end
        ss = round(10 * par.nSamp_AWG);
        ee = numel(TxSampl) - round(10 * par.nSamp_AWG);
        meanV = mean(TxSampl);
        TxSampl(1:ss - 1) = meanV;
        TxSampl(ee + 1:end) = meanV;
        DummySamplLen = 512 * ceil(numel(TxSampl) / 512) - numel(TxSampl);
        TxSig = [TxSampl; meanV * ones(DummySamplLen,1)];
        TxSig = TxSig - mean(TxSig);
        TxSig = sqrt(par.TxSymAvePow) * TxSig / sqrt(mean(abs(TxSig).^2,1));
        TxSig = TxSig / max(abs(TxSig));
        if floor(numel(TxSig) / par.nSamp_AWG) == numel(TxSig) / par.nSamp_AWG
            break
        end
        par.DummyLen = par.DummyLen + 1;
        assert(par.DummyLen <= 5e4,'Cannot reconstruct AWG sample length.');
    end

    % Use the same input states for all five regimes and both models.
    tx = resample(double(TxSig(:)),pTx,qTx);
    ix0 = 2 * (numel(prefix) + positions - 1) + 1;
    L = par.lags;
    valid = find(ix0 - 2 * max(L) >= 1 & ix0 - 2 * min(L) + 1 <= numel(tx));
    st = RandStream('mt19937ar','Seed',par.seed + b);
    s = valid(sort(randperm(st,numel(valid),par.Nstates)));
    ix = ix0(s) - 2 * L;
    rows = (b - 1) * par.Nstates + (1:par.Nstates);
    % Retain the acquisition analysis's single-precision storage before fitting.
    X(rows,:) = single([tx(ix),tx(ix+1)]);
    P = round(numel(TxSig) * rs / par.AWG_Rsampl * ns);
    assert(mod(P,ns) == 0 && preLen + ns * M <= P,'Invalid AWG period.');

    for j = 1:nr
        filename = fullfile(metadata_folder,sprintf('DSOdata_%s_%d.bin',tag{j},ii_end));
        rx = resample(double(readDSOBinary(filename)),pRx,qRx);
        start = start_frame(b,j);
        assert(start + ns * M - 1 <= numel(rx),'Incomplete payload: %s',filename);
        y = mean(reshape(rx(start:start + ns * M - 1),ns,[]),1).';
        z = reshape(y,n + g,nb);
        guard = floor(g/2)+1:g-max(3,ceil(0.05*g));
        baseline = z(n + guard,:);
        Y(rows,j) = single(y(positions(s)) - mean(baseline(:)));

        % Repeatability uses all payload symbols in two consecutive periods.
        [signalPower(b,j),noisePower(b,j)] = repeatPower(rx,start,P,ns,positions,preLen);
    end
end

%% Fig. 3a: pool powers across blocks before converting to dB
RepeatabilitySNR_dB = nan(nr,1);
for j = 1:nr
    ok = isfinite(signalPower(:,j)) & isfinite(noisePower(:,j)) & noisePower(:,j) > 0;
    if ~all(ok)
        warning('%s: %d blocks excluded from SNR only.',Regime{j},sum(~ok));
    end
    ps = sum(signalPower(ok,j));
    if ps > 0
        RepeatabilitySNR_dB(j) = 10 * log10(ps / sum(noisePower(ok,j)));
    end
end

%% Fig. 3b: hold out whole blocks and select lambda on the next fold
K = par.Kfold;
fold = repelem(mod((0:N-1)',K) + 1,par.Nstates);
pL = nan(size(Y));
pNL = pL;
lamL = zeros(K,nr);
lamNL = lamL;
for k = 1:K
    fprintf('Cross-validation fold %d/%d.\n',k,K);
    it = (fold == k);
    iv = (fold == mod(k,K) + 1);
    iff = ~(it | iv);
    assert(any(it) && any(iv) && any(iff),'Empty CV partition.');
    for j = 1:nr
        [pL(it,j),lamL(k,j)] = ridgePredict(X,Y(:,j),iff,iv,it,par.lambda);
    end
    [pNL(it,:),lamNL(k,:)] = volterraPredict(X,Y,iff,iv,it,par.lambda);
end

sst = sum((Y - mean(Y,1)).^2,1);
assert(all(sst > 0) && all(isfinite([pL(:);pNL(:)])),'Invalid response or predictions.');
R2_linear = (1 - sum((Y - pL).^2,1) ./ sst).';
R2_nonlinear = (1 - sum((Y - pNL).^2,1) ./ sst).';
DeltaR2 = R2_nonlinear - R2_linear;

%% Save results
T = table(Regime,RepeatabilitySNR_dB,R2_linear,R2_nonlinear,DeltaR2);
disp(T);
writetable(T,fullfile(results_folder,'RegimeSummary.csv'));
save(fullfile(results_folder,'Results.mat'),'par','T','lamL','lamNL','signalPower','noisePower');
if plot_on
    figure('Color','w','Position',[100 100 1000 400]);
    subplot(1,2,1); bar(RepeatabilitySNR_dB);
    ylabel('Repeatability SNR (dB)'); xticks(1:nr); xticklabels(Regime); grid on;
    subplot(1,2,2); bar([R2_linear,R2_nonlinear]);
    ylabel('Held-out R^2'); xticks(1:nr); xticklabels(Regime); grid on;
    legend('FIR','Volterra','Location','northwest');
    exportgraphics(gcf,fullfile(results_folder,'NonlinearAnalysis.png'),'Resolution',300);
end
toc;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Local functions
function [ps,pn] = repeatPower(rx,anchor,P,ns,positions,preLen)
    edge = 16 * ns;
    radius = 2 * ns;
    first = edge + 1 + mod(anchor - edge - 1,ns);
    assert(mod(P,ns) == 0 && first + 2 * P - 1 <= numel(rx) - edge,...
        'DSO capture does not contain two full usable AWG periods.');
    assert(preLen > 0 && preLen <= P,'Invalid preamble length.');

    % Each symbol starts on the same sample grid in both periods.
    phase = 1 + mod(anchor - first + ns * (positions(:).' - 1),P);
    ix = first - 1 + phase + (0:ns - 1).';
    Y = [mean(rx(ix),1).',mean(rx(ix + P),1).'];

    % Check nominal period using corresponding preamble samples, without
    % shifting the payload pair to maximize its agreement.
    ixPre = first + mod(anchor - first - preLen + (0:preLen - 1),P);
    ref = rx(ixPre);
    offsets = -radius:radius;
    C = nan(size(offsets));
    for k = 1:numel(offsets)
        C(k) = normCorr(ref,rx(ixPre + P + offsets(k)));
    end
    corr0 = C(radius + 1);
    [best,j] = max(C,[],'omitnan');
    delta = offsets(j);
    if ~isfinite(corr0) || corr0 < 0.35 || ~isfinite(best) || abs(delta) > 2
        ps = NaN;
        pn = NaN;
        return
    end
    y1 = Y(:,1);
    y2 = Y(:,2);
    ps = mean((y1 - mean(y1)) .* (y2 - mean(y2)));
    pn = mean((y1 - y2).^2) / 2;
end

function v = readDSOBinary(filename)
    fid = fopen(filename,'rb');
    assert(fid >= 0,'Cannot open %s.',filename);
    closeFile = onCleanup(@() fclose(fid)); %#ok<NASGU>
    assert(fseek(fid,0,'eof') == 0,'Cannot determine binary length: %s.',filename);
    nbytes = ftell(fid);
    assert(nbytes > 0 && mod(nbytes,4) == 0,'Invalid single-precision binary length: %s.',filename);
    assert(fseek(fid,0,'bof') == 0,'Cannot rewind %s.',filename);
    [v,count] = fread(fid,inf,'single=>single');
    assert(count * 4 == nbytes && all(isfinite(v)),...
        'Incomplete or nonfinite DSO data: %s.',filename);
end

function c = normCorr(x,y)
    x = double(x(:));
    y = double(y(:));
    x = x - mean(x);
    y = y - mean(y);
    d = norm(x) * norm(y);
    if d <= 0
        c = NaN;
    else
        c = (x' * y) / d;
    end
end

function [pred,lambda] = ridgePredict(X,y,iff,iv,it,lams)
    [A,b,mu,sc,ym] = standardizeFit(X(iff,:),y(iff));
    V = (X(iv,:) - mu) ./ sc;
    yv = y(iv);
    G = (A.' * A) / size(A,1);
    v = (A.' * b) / size(A,1);
    I = eye(size(G));
    loss = inf(size(lams));
    for j = 1:numel(lams)
        w = (G + lams(j) * I) \ v;
        loss(j) = mean((yv - (V * w + ym)).^2);
    end
    [~,j] = min(loss);
    lambda = lams(j);
    % Refit on training + validation; test blocks remain held out.
    [A,b,mu,sc,ym] = standardizeFit(X(iff | iv,:),y(iff | iv));
    G = (A.' * A) / size(A,1);
    v = (A.' * b) / size(A,1);
    w = (G + lambda * I) \ v;
    pred = ((X(it,:) - mu) ./ sc) * w + ym;
end

function [A,b,mu,sc,ym] = standardizeFit(X,y)
    mu = mean(X,1);
    sc = std(X,1,1);
    sc(sc < 1e-10) = 1;
    ym = mean(y);
    A = (X - mu) ./ sc;
    b = y - ym;
end

function [pred,lambda] = volterraPredict(X,Y,iff,iv,it,lams)
    nr = size(Y,2);
    [alpha,M] = fitVolterraKernel(X(iff,:),Y(iff,:),lams);
    V = applyVolterraKernel(X(iv,:),alpha,M);
    V = reshape(V,nnz(iv),nr,numel(lams));
    loss = reshape(mean((V - Y(iv,:)).^2,1),nr,numel(lams));
    [~,j] = min(loss,[],2);
    lambda = reshape(lams(j),1,[]);

    % Refit on training + validation with the selected lambda for each regime.
    u = unique(lambda);
    [alpha,M] = fitVolterraKernel(X(iff | iv,:),Y(iff | iv,:),u);
    [~,j] = ismember(lambda,u);
    pred = applyVolterraKernel(X(it,:),alpha(:,(j - 1) * nr + (1:nr)),M);
end

function [alpha,M] = fitVolterraKernel(X,Y,lams)
    [A,B,mu,sc,ym] = standardizeFit(X,Y);
    n = size(A,1);
    nr = size(Y,2);
    K = zeros(n,n);
    for i = 1:256:n
        ix = i:min(i + 255,n);
        K(:,ix) = volterraKernel(A,A(ix,:));
    end
    km = mean(K,1);
    kg = mean(km);
    for i = 1:256:n
        ix = i:min(i + 255,n);
        K(:,ix) = K(:,ix) - km.' - km(ix) + kg;
    end
    % Exact dual ridge regression; loss = MSE + lambda * squared weight norm.
    alpha = zeros(n,nr * numel(lams));
    id = 1:(n + 1):(n * n);
    kd = K(id);
    for j = 1:numel(lams)
        K(id) = kd + n * lams(j);
        C = chol(K,'lower');
        alpha(:,(j - 1) * nr + (1:nr)) = C.' \ (C \ B);
        clear C;
    end
    M = struct('A',A,'mu',mu,'sc',sc,'ym',ym,'km',km,'kg',kg);
end

function Y = applyVolterraKernel(X,alpha,M)
    X = (X - M.mu) ./ M.sc;
    nr = size(alpha,2);
    Y = zeros(size(X,1),nr);
    for i = 1:256:size(X,1)
        ix = i:min(i + 255,size(X,1));
        K = volterraKernel(X(ix,:),M.A);
        K = K - mean(K,2) - M.km + M.kg;
        Y(ix,:) = K * alpha + repmat(M.ym,1,nr / numel(M.ym));
    end
end

function K = volterraKernel(A,B)
    % Exact unique monomials of orders 1, 2 and 3; each degree is scaled by d/Ndegree.
    d = size(A,2);
    s1 = A * B.';
    s2 = (A.^2) * (B.^2).';
    s3 = (A.^3) * (B.^3).';
    K = s1 + (s1.^2 + s2) / (d + 1) + ...
        (s1.^3 + 3 * s1 .* s2 + 2 * s3) / ((d + 1) * (d + 2));
end

